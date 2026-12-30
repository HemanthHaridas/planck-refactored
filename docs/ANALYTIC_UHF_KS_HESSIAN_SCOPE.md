# What do analytic UHF, RKS and UKS Hessians need beyond the RHF one?

Answer, 2026-12-23, for Open Work item 12. The RHF Hessian and the machinery it built are in
[ANALYTIC_HESSIAN.md](ANALYTIC_HESSIAN.md); its IR and Raman route is in
[ANALYTIC_PROPERTY_DERIVATIVES.md](ANALYTIC_PROPERTY_DERIVATIVES.md). The work landed in #257
(UHF), #260 (RKS), #261 (UKS), #263 (dispersion) and `hessian/range-separated` (range-separated
exchange). What is left is under [What remains](#what-remains).

## Short answer

**UHF needed almost no new integral code.** Every integral pass of the RHF Hessian already took
general densities, except the explicit ERI Hessian, which hard-coded the RHF two-particle density.
The rest is PySCF's `hessian/uhf.py`: the RHF CPHF and assembly with each term split by spin.

**KS adds the exchange-correlation terms**, at fixed density on a grid fixed in space:
- the XC second derivatives;
- the XC part of the derivative Fock, V_xc^x;
- f_xc in every response.

One function builds the XC terms for RKS and UKS, and one builder makes every response for RHF,
UHF, RKS and UKS. The grid-weight derivatives are left out, as PySCF does, so the KS Hessian is
admitted only on the default grid or finer (measurement below).

**What runs analytically now**, under `hessian analytic` and `hessian auto` (frequencies,
geomopt+frequency, and the transition-state starting Hessian):

| Reference | Functionals | IR | Raman | Bases, environment |
|---|---|---|---|---|
| RHF | — | yes | yes | Cartesian, spherical, ECP, symmetry, MPI, RI-JK |
| UHF | — | yes | refused | Cartesian, spherical, ECP, symmetry |
| RKS, UKS | LDA, GGA, global and range-separated (erf) hybrids, with or without D3/D4 | yes | refused | Cartesian, spherical, symmetry; `grid fine` or `ultrafine`, default policy |

Everything else is refused by name under `hessian analytic` and takes the semi-numerical
Hessian under `hessian auto`, with the reason logged.

**The reference, in place (2026-12-30).** Every analytic Hessian works on the converged
reference the calculator holds, as the HF one always did: the KS Hessian rebuilds only the
quadrature (`prepare_quadrature_for_calculator`, as the analytic KS gradient does). It used to
rerun the reference SCF through `prepare_current_geometry`, whose geometry transition cleared the
published results (a planck-dft saddle search's record lost its gradient) and turned symmetry
off. Its callers arrive from a converged single point or from an optimizer whose last SCF is at
the current geometry; without a converged reference it stops by name. With symmetry on it now
takes the symmetry-unique columns, as HF does.

## What each reference adds

| Piece | Where | UHF | RKS | UKS |
|---|---|---|---|---|
| S^x, h^x, explicit 1e Hessian, ECP, V_nn | `_compute_1e_hessian`, `ECP::_compute_ecp_hessian`, `nuclear_repulsion_hessian` | as RHF, P = Pα + Pβ, the UHF W | as RHF | as UHF |
| Explicit ERI Hessian | `eri_hessian_from_gamma` (one traversal, Γ as a parameter) | the UHF Γ | the RHF Γ, exchange × c | the UHF Γ, exchange × c |
| Derivative Fock G^x | `derivative_fock(channels)` | `{Pt, 1, Pσ, −1}` per spin, one pass | `{P, 1, P, −½c}` | `{Pt, 1, Pσ, −c}` |
| Every response G(D) | `response` (`src/freq/analytic_hessian.cpp`) | J[Dα + Dβ] − K[Dσ] | J − ½cK + f_xc | J[Dα + Dβ] − cK[Dσ] + f_xc,σ |
| CPHF / CPKS operator | `gmres_batch` | `OrbitalHessian::uhf` | `ks_orbital_hessian` | `ks_orbital_hessian`, α and β stacked |
| XC second derivatives, V_xc^x | `DFT::ks_xc_nuclear_terms` (`src/dft/analytic_hessian.cpp`) | — | one density, unpolarized | α and β, polarized |
| f_xc | `RKSXCKernel::apply`, `UKSXCKernel::apply_batch` | — | one grid pass per density | all perturbations in one pass |
| IR | `property_derivatives` (2n+1) | field CPHF per spin | field CPKS | field CPKS per spin |

The KS terms reach the Freq library through `KSHessianTerms` (`src/freq/analytic_hessian.h`):
- the explicit XC Hessian;
- V_xc^x, one per coordinate for RKS and interleaved per spin for UKS;
- the exact-exchange fraction c;
- an f_xc callback.

The Freq library therefore needs no grid. Symmetry-unique columns, MPI striping and the
spherical and ECP skins are unchanged: the covariance argument holds per spin.

## How it is built

### UHF (#257)

- **Γ as a parameter.** `eri_hessian_from_gamma` is the one traversal of the explicit ERI
  Hessian, with the RHF form as its wrapper, bitwise unchanged (`HESSIAN_TERMS_QUICK` checksum at
  1 and 4 threads). `planck-hessian-terms` checks the UHF overload against FD of the UHF 2e
  gradient (3.8e-11), and the RHF form at Pα = Pβ = P/2 (exact). A wrong exchange factor fails
  both checks (0.16, 0.38 relative).
- **Derivative Fock.** No production code was needed: `derivative_fock` already took channels and
  had the RI-JK twin. The two channels equal FD of `_compute_2e_fock_uhf_direct` per spin (6.8e-12).
  The α channel with Pβ's exchange density fails at 0.79.
- **CPHF**, both spins and every coordinate in one block solve:

      (e_a − e_i) U^σ_ai + [G_σ(dP_U)]_ai
          = −(F^x_σ,ai − e_i S^x_ai) + [C_vσᵀ (J[D_α + D_β] − K[D_σ]) C_oσ]_ai,
      D_τ = C_oτ S^x_oo,τ C_oτᵀ,  U^σ_oo = −½ S^x_oo,σ

  (`solve_uhf_nuclear_response`; PySCF `hessian/uhf.py` `solve_mo1`). `planck-uhf-nuclear-response`:
  dPσ/dx equals five-point FD of converged UHF densities on C1 water⁺ / 6-31G (1.8e-8 relative).
  Closed-shell water as UHF gives the RHF dP/dx (7.4e-14). K of both spins' oo density fails
  both checks.
- **Assembly**, as PySCF's `hess_elec` with the RHF factors 4, 4, 2 halved per spin: one spin
  loop with occupation f (RHF one channel with f = 2, UHF two with f = 1). The RHF Hessian is
  bitwise unchanged.
- **IR.** `property_derivatives` runs per spin with occupation f, the field CPHF stacked on
  `OrbitalHessian::uhf`. Every RHF IR and Raman results JSON (19 cases) is bitwise unchanged.

### RKS (#260) and UKS (`hessian/uks`)

The grid is fixed in space: its points and weights do not move with the atoms, only the basis
functions do. That is PySCF's definition, and it gives every XC term a clean oracle: finite
differences with the basis moved and the grid held.

- **XC terms, one function for both references.** `ks_xc_nuclear_terms` takes one density (RKS,
  unpolarized functionals) or two (UKS, polarized). Per point it builds:
  - a_s = w v_ρs;
  - M_st = w ∂²(Σ_c v_σc σ_c)/∂∇ρ_s∂∇ρ_t, so that b_s = w ∂E/∂∇ρ_s = Σ_t M_st ∇ρ_t;
  - the kernel F over the variables (ρ_s, σ_c), in libxc's polarized order.

  The ρ^{xy} and AO-motion terms are the RKS ones per channel with (a_s, b_s, P_s). The
  second-order terms are Σ_ij Q_iᵀ F_ij Q_j + Σ_st ∇ρ_s^xᵀ M_st ∇ρ_t^y, and W = F Q is also the
  density response of V_xc^x. RKS is the ns = 1 case. GGA needs the AO third derivatives,
  `evaluate_ao_third_derivatives_on_grid` (`src/dft/ao_grid.h`), from the 1-D recurrence
  g_l' = l g_{l−1} − 2α g_{l+1}.
- **One response builder.** `response` makes J − ½cK[D], or per spin J[Dα + Dβ] − cK[Dσ], plus
  f_xc. It serves the oo block, the CPKS action (`ks_orbital_hessian` on `SpinBlocks`), G(dP) in
  the assembly, and the field Fock. Without KS terms it builds the HF paths' channels in their
  order, so the HF Hessians cannot drift.
- **Driver.** `DFT::Driver::compute_analytic_ks_hessian` builds the terms on Cartesian AOs, as the
  KS potential does. `analytic_ks_hessian_refusal` (`src/dft/ks_evaluator.cpp`) reads only the
  input and the functionals, so `planck-dft` refuses `hessian analytic` before the SCF, as
  `hartree-fock` does. One selector, `compute_selected_ks_hessian` (`src/dft/driver.cpp`), serves
  the frequency run and the transition-state starting Hessian, as HF's `compute_selected_hessian`
  does.

### Dispersion (Open Work item 12a)

D3 and D4 depend on the nuclei alone, so their Hessian is an additive block with no orbital
response. `DFT::Dispersion::hessian` takes central differences (h = 1e-4 Bohr) of the analytic
dispersion gradient, `compute_at` at 6N displaced geometries with no SCF, and
`compute_analytic_ks_hessian` adds the block. Dispersion has no dipole, so the IR intensities
change only through the modes. `water_rks_pbe_d3bj_analytic_hessian_631g`, which replaces the
refusal case `water_rks_pbe_d3_analytic_hessian_rejected`, checks it in two ways:

- **The block,** Planck's PBE-D3 Hessian minus its PBE one, against simple-dftd3's analytical D3
  Hessian (`dftd3_get_dispersion_hessian`) through pyscf-dispersion 1.7.0, a separate build and
  version: within 2.8e-12 Eh/Bohr² on a block of 1.8e-5, and the D3 energies are equal to every
  digit. Its macOS arm64 wheel is the one pyscf/dispersion#14 builds; how to install it is in
  `tests/pyscf/d3_hessian_references.py`. A second check never touches a gradient: second
  differences of the D3 energy from `planck-dft` single points (`--energy-fd`). They agree to
  5.5e-10 at h = 1e-3 and 2.2e-9 at h = 2e-3; the 4× is that stencil's own O(h²).
- **The total** against PySCF `hessian.RKS` (PBE) plus the library's block
  (`analytic_hessian_references.py --add-hessian`): every element within 1.2e-10 Ha/Bohr², the IR
  intensities within 3e-6 km/mol.

### Range-separated exchange (Open Work item 12)

A range-separated hybrid's exact exchange is c_fr K + c_sr K_SR(ω), K_SR on the erfc kernel, the
SCF's own split (`fock_exchange_coefficient`, `short_range_exchange_coefficient`,
`range_separation_omega`). K enters the Hessian in three places, and each now runs a second pass
of the same exchange densities on the erfc kernel, J dropped (it is never attenuated):

- the response `G(dP)`: the oo block, the CPKS action, the assembly and the field Fock
  (`fock_batch` with a kernel);
- the derivative Fock K^x (`_compute_derivative_fock` with a kernel);
- the explicit ERI Hessian (`_compute_eri_hessian` with a kernel: exchange term only).

One helper, `add_short_range_exchange` (`src/freq/analytic_hessian.cpp`), builds that pass from
the full-range channels for the response and the derivative Fock, RKS (−½ c_sr) and UKS
(−c_sr). The integrals needed no new recurrence. The derivative formulas do not depend on the
kernel, so the second-derivative block kernel takes the erf/erfc passes the RI derivative loops
already use (`hgp_block::kernel_passes`, `allow_attenuated`); the HGP first-derivative block
kernel does the same in the derivative Fock. The per-component fallbacks build erfc as
full − erf, as every OS element does. Coulomb runs one pass at sign 1, so the Coulomb results
are unchanged.

## Decision: grid-weight derivatives left out

Planck's KS gradient includes the Becke weight derivatives, so its semi-numerical Hessian does
too. An analytic KS Hessian could (a) leave them out, as PySCF's CPU Hessian does (it refuses grid
response), gated element by element against PySCF on the same grid; or (b) include them, the
exact second derivative of Planck's energy, gated only against Planck's own finite differences.
**Decided 2026-12-22: (a).** It can be proven element by element, and the measurement below shows
it is the more accurate one on the default grid.

**Measured, 2026-12-22.** B3LYP / Cartesian 6-31G\*, at Planck's own `geomoptfreq` geometries
(`geomopt_grad_tol 1.5e-5`), PySCF 2.15.0 on the same grid. A is PySCF's analytic Hessian (no weight
terms). FDw and FD0 are central differences of its analytic gradients with and without grid
response, at Planck's step of 0.005 Bohr. All share one harmonic analysis with Planck's masses.

| Case | Grid | FDw − FD0 (the weight terms) | FD0 − A (step error) | A − FDw (what (a) gives up) |
|---|---|---|---|---|
| water | default (`fine`, PySCF level 5) | 0.014–0.020 cm⁻¹ | 0.03–0.06 | ≤ 0.05 |
| H2O2 | default | ≤ 0.08 (torsion; others ≤ 0.04) | ≤ 0.21 (torsion) | ≤ 0.29 (torsion; others ≤ 0.04) |
| water | `coarse` (level 1) | 0.4–0.6 | 0.2–0.4 | ≤ 0.37 |
| H2O2 | `coarse` | ≤ 4.3 | ≤ 18.5 | **19** (938 against 957 cm⁻¹) |

On the default grid, leaving the weight terms out costs at most about 0.1 cm⁻¹, less than the
semi-numerical Hessian's own step error. On `coarse` it is unusable. The rule: `pyscf-nwchem-2.13`
at `fine` or `ultrafine` with no radial or angular override. `normal`, the other policies and the
overrides are unmeasured, so they are refused too (`hessian auto`: semi-numerical). The same runs
check Planck's KS gradient grid response: its semi-numerical Hessian equals PySCF's FDw to
≤ 8.3e-8 Ha/Bohr² per element, frequencies to 0.001 cm⁻¹.

## Validation

**Against PySCF 2.15.0,** on Planck's GBS files with CODATA 2018 Bohr
(`tests/pyscf/analytic_hessian_references.py`). Every element is pinned at 5e-9 Ha/Bohr² and every
IR intensity at 1e-3 km/mol. The `--ir` option builds the IR reference: PySCF's analytic Hessian
with five-point dipole derivatives (h = 1e-3 Bohr) on the reference geometry's grid held fixed, its
SCFs at `conv_tol_grad` 1e-11 (at 1e-9 the derivatives drifted as 1/h, 7e-4 km/mol). It
reproduces the RKS pins to 1e-6 km/mol.

| Case | Reference, basis | Hessian, max element error | IR |
|---|---|---|---|
| `oh_uhf_analytic_hessian_631gd` (under `auto`) | UHF, Cartesian 6-31G\* | 3.3e-10 | 3e-5–1.5e-4 |
| `h2o_cation_uhf_analytic_hessian_spherical_631gd` | UHF, C1, spherical | 3.0e-10 | as above |
| `h2o_cation_uhf_analytic_hessian_631gd_symm` | UHF, 6 of 9 columns | frequencies equal symmetry off to 1.2e-10 cm⁻¹ | — |
| `water_c2v_rks_pbe_analytic_hessian_symm_631g` | RKS PBE, C2v, 6 of 9 columns | frequencies equal symmetry off to 9.2e-10 cm⁻¹, IR to 4.9e-10 | — |
| `water_cation_c2v_uks_pbe_analytic_hessian_symm_631gd` | UKS PBE, C2v, 6 of 9 columns | frequencies to 3.6e-11 cm⁻¹, IR to 2.2e-11 | — |
| `water_rks_svwn_analytic_hessian_631g` | RKS SVWN, Cartesian | 4.1e-10 | ≤ 7e-6 |
| `water_rks_svwn_analytic_hessian_spherical_631gd` | RKS SVWN, spherical | 4.2e-10 | — |
| `water_rks_pbe_analytic_hessian_631g` (under `auto`) | RKS PBE, Cartesian | 2.3e-10 | ≤ 7e-6 |
| `water_rks_b3lyp_analytic_hessian_spherical_631gd` | RKS B3LYP, spherical | 7.2e-10 | ≤ 7e-6 |
| `h2o_cation_uks_svwn_analytic_hessian_631gd` | UKS SVWN, C1, Cartesian | 2.7e-10 | ≤ 1.6e-6 |
| `h2o_cation_uks_pbe_analytic_hessian_631gd` (under `auto`) | UKS PBE, C1, Cartesian | 2.6e-10 | ≤ 1.0e-6 |
| `h2o_cation_uks_b3lyp_analytic_hessian_spherical_631gd` | UKS B3LYP, C1, spherical | 1.7e-9 | ≤ 1.1e-6 |
| `water_rks_camb3lyp_analytic_hessian_631g` | RKS CAM-B3LYP (c_fr 0.65, c_sr −0.46), Cartesian | 4.6e-10 | ≤ 2e-6 |
| `water_rks_hjspbe_analytic_hessian_spherical_631gd` | RKS HJS-PBE (c_fr 0, c_sr 0.25, ω 0.11), spherical | 5.8e-10 | ≤ 2e-6 |
| `h2o_cation_uks_camb3lyp_analytic_hessian_spherical_631gd` | UKS CAM-B3LYP, C1, spherical | 2.8e-9 | ≤ 2e-6 |

Every Hessian also passes Planck's own checks. Before symmetrizing, H − Hᵀ is ≤ 4.4e-11, and the
field and nuclear routes to ∂μ/∂x agree to ≤ 2.6e-10 a.u. The UHF analytic frequencies equal the
semi-numerical ones to 0.09 cm⁻¹, the semi-numerical step error.

**Term by term against finite differences.**
- `planck-hessian-terms`: the UHF ERI Hessian and derivative Fock (above).
- `planck-ks-hessian-terms` (C1 water / 6-31G, random densities, RKS and UKS with SVWN and PBE):
  the explicit XC term against FD of the fixed-grid XC gradient Σ_s [v_ρs ρ_s^x + ∂E/∂∇ρ_s·∇ρ_s^x],
  and V_xc^x per spin against FD of `assemble_xc_matrix`. The worst cases are UKS PBE at 4.3e-8
  and 7.3e-9 relative. Those errors grow 15.5× and 16× when h doubles, which is h⁴.
- The AO third derivatives against FD of the AO Hessian (3.7e-7 at h = 2.5e-4 Bohr). The O 1s
  primitives, α ≈ 5500, make FD of AO derivatives converge slowly.

**Each term fails its check when broken:**

| Break | Fails |
|---|---|
| K of both spins' dP in the UHF response | UHF pins (6.3e-2, 8.2e-2) |
| K of both spins' field density | UHF IR (OH 16.54 → 22.02) and the route check |
| the cross-atom ρ^{xy} term at factor 1 | RKS explicit XC term (87) |
| V_xc^x without f_ρρ | RKS V_xc^x (2.6) |
| no f_xc in the RKS response | RKS pins (2.4e-2, 1.9e-2) |
| c = 1 in the KS ERI Hessian, or no ∇ρ^x·∇ρ^y | RKS GGA and hybrid pins |
| an HF field Fock build (no f_xc) | every RKS IR pin |
| no σ_αβ weight in M | UKS GGA terms (5.0, 0.36) |
| no f_xc in the UKS responses | UKS PBE (6.1e-2) |
| c = 1 in the UKS derivative Fock | UKS B3LYP (1.56) |

**Unchanged paths.** The RHF Hessians equal a pre-change binary bitwise. The UHF HF path builds
the same channels in the same order by construction, and its pins hold. Under `hessian auto`, two
RKS cases switched to the analytic Hessian and still pass their pins:
`water_rks_b3lyp_geomoptfreq_spherical_631gd`, and `vinyl_alcohol_13shift_b3lyp_tsopt_321g`
(start and final check). No UKS case switched. The refusals are gated by
`water_rks_svwn_coarse_analytic_hessian_rejected` (no SCF run),
`water_rks_svwn_coarse_hessian_auto_seminumerical` and `water_uhf_raman_analytic_hessian_rejected`.

**HSE06 is not a fixture.** Planck's HSE06 Hessian misses PySCF's by 4.8e-7 Ha/Bohr² (water,
spherical 6-31G\*), with clean internal checks (H − Hᵀ 4e-11, dipole routes 1.4e-10) and the
energies equal to 2e-11 Eh. HJS-PBE has the same exact exchange (c_fr 0, c_sr 0.25, ω 0.11)
without wPBEh and matches to 5.8e-10, so the miss is wPBEh in libxc: Planck's pin predates
libxc 7.1.0's `EGscut` fix, which PySCF's 7.1.2 carries, and f_σσ jumps 7e-4 at that seam against
4.6e-6 for v_σ (`docs/WPBEH_SMOOTH_RESEARCH_SCOPE.md`). The libxc bump (Open Work §3) should close
it; HSE06 runs analytically meanwhile, unpinned.

**Term by term, range separation** (`planck-hessian-terms`, C1 H2O2 / 6-31G\*, ω = 0.33): erfc
K^x against FD of the erfc Fock build (3.9e-12 relative), the erfc exchange ERI Hessian against
FD of the erfc 2e gradient (2.1e-11), and the attenuated second-derivative block kernel against
the per-component one on every block of water / 6-31G\*.

**Ruled out as a fixture.** UKS ωB97X: PySCF's SCF did not converge at 1e-13. OH under SVWN: its degenerate π pair kept PySCF's SCF from
converging at 1e-13 (Planck's took many DIIS restarts). The C1 water cation replaced it.

## What remains

**Features**, each refused by name today. Those marked "item 12" are its remaining steps in
`vault/Status/Open Work.md`:
- **UHF Raman** (item 12): the UHF polarizability derivatives on the RHF 2n+1 route.
- **UHF with RI-JK** (item 12): a fitted UHF ERI Hessian twin; the RHF one is
  `docs/RI_JK_HESSIAN.md`.
- **KS Raman** (item 12): ∂α/∂x needs the third functional derivative of E_xc with the field
  densities, and the nuclear derivative of f_xc, which the HF route has no counterpart for.
- **KS with RI-JK** (item 12).
- **Meta-GGAs:** τ's second derivative, on `grid ultrafine` as their gradients.
- **VV10:** its second derivative is a step of `docs/META_GGA_SCOPE.md`.
- **Double hybrids and correlated methods:** second-order response, ruled out in
  ANALYTIC_HESSIAN.md.
- **PCM:** the cavity second derivatives.
- **ROHF:** needs item 6's ROHF orbital Hessian.
- **`grid normal` and the other grid policies:** unmeasured; the table above would need a row
  for each.

**Gates not yet in the suite:**
- **KS under MPI.** Checked by hand, 2026-12-23: 2 ranks against serial, 2.0e-12 (UKS PBE) and
  4.6e-12 (RKS PBE) Ha/Bohr². No `*_mpi_smoke` case covers UHF or KS.
- **An ECP radical** (UHF or UKS, e.g. HI⁺ / def2-SVP): no case. The ECP terms are the RHF ones.

**Cost, not measured for KS.** The RHF analytic Hessian is 4–12× faster than the semi-numerical
one, and UHF should cost about twice RHF's response. For KS the f_xc kernel was the cost of every
response iteration (2.08 s of one RKS B3LYP α on the unpruned grid, against 0.04 s for J and K).
The RKS callback still runs one grid pass per density. `UKSXCKernel::apply_batch` runs all of
them in one pass and is the shape to copy. The KS speedup over the semi-numerical Hessian must be
measured, not assumed.
