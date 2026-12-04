# What does `planck-dft` need to support meta-GGA functionals?

Scope, opened 2026-10-26. Steps 1 (energies) and 2 (gradients, geomopt,
frequencies) landed 2026-12-04 (PR #189); steps 3–4 and the τ-aware pruning
rule are open. When they land, rewrite this doc as the full answer. Status lives
in `vault/Status/Open Work.md` (item 3).

## Answer so far

- **Energies work.** τ-dependent meta-GGAs run as RKS and UKS single points,
  equal to PySCF to ≤ 4.8e-11 Eh. That is the same floor as a PBE control.
- **Analytic gradients, geometry optimization and frequencies work, on
  `grid ultrafine` only.**
  - The τ term matches PySCF to ≤ 3.8e-10 Ha/Bohr and Planck's own
    fourth-order energy FD to ≤ 1.4e-9.
  - An orientation audit found the default grid too noisy for meta-GGA
    gradients: benzene M06-L is 4.9e-5 Ha/Bohr, over the 3e-5 default tier.
    `@ultrafine` passed on every fixture (worst 9.8e-6), so it is required.
  - Long term, a τ-aware pruning rule ("V5") should replace that
    requirement (step 2, item 4).
- **Everything else is refused by name:** the response properties (TDDFT,
  SOSCF, stability, polarizability), double hybrids, Laplacian-dependent
  functionals and VV10.
- **Next:** step 3 (the response kernel), step 4 (VV10), and V5.

## What runs today

| | Status |
|---|---|
| Functionals | Any τ-dependent libxc meta-GGA by name or id: pure (r2SCAN, TPSS, M06-L), global hybrid (M06-2X), range-separated erf hybrid (M11), combined `hyb_mgga_xc` (r2SCAN0, TPSSh) |
| Single points | RKS and UKS; Cartesian and spherical; symmetry on or off; OpenMP and `planck-mpi`; any grid |
| Gradients, geomopt, frequencies | RKS and UKS, Cartesian and spherical, on `grid ultrafine` with the default `grid_policy` and no radial or angular override (`validate_qualified_meta_gga_grid`); every other grid is refused by name |
| Refused by name | TDDFT, SOSCF, stability, polarizability and Raman (step 3), double hybrids |
| Refused by name, in the grid layer | Laplacian-dependent functionals (BR89, TB09); VV10 functionals (ωB97M-V, B97M-V, ωB97X-V) |
| Not tested | PCM and D3 with a meta-GGA. Neither depends on τ, but no case covers them |

Input needs nothing new. A libxc name or id resolves through the `Custom`
path (`resolve_libxc_name_or_id`, `src/io/io.cpp`):

```
exchange    mgga_x_r2scan
correlation mgga_c_r2scan
```

## How it works

The kinetic-energy density, per spin, in libxc's convention:

$$
\tau_\sigma(\mathbf r) = \tfrac12 \sum_{i\in\sigma} |\nabla\psi_i|^2
= \tfrac12 \sum_{\mu\nu} P^\sigma_{\mu\nu}\, \nabla\phi_\mu \cdot \nabla\phi_\nu .
$$

It is a contraction of the density matrix, like ρ and ∇ρ. The KS matrix gains
one term:

$$
V^{\tau}_{\mu\nu} = \sum_g w_g\, v_\tau(g)\, \tfrac12\, \nabla\phi_\mu(g) \cdot \nabla\phi_\nu(g) .
$$

Both need only the AO gradients the GGA path already evaluates. In the code:

- **τ on the grid** (`evaluate_density_channel`, `src/dft/xc_grid.cpp`).
  τ = ½ Σ_k (∇_kφ) P (∇_kφ)ᵀ, computed in the same AO-block loop as ρ and ∇ρ.
  It is computed only when a functional is a meta-GGA (`needs_tau`), so LDA
  and GGA runs do the same work as before.
- **libxc** (`Functional::evaluate_mgga_exc_vxc`, `src/dft/base/wrapper.h`).
  It calls `xc_mgga_exc_vxc` with the GGA path's chunked, threaded shape and a
  zero `lapl` buffer. v_τ lands in `XCGridEvaluation::vtau`.
- **V^τ** (`assemble_xc_matrix`, `src/dft/ks_matrix.cpp`). Per AO block it is
  Σ_k ∇_kΦᵀ diag(w v_τ / 4) ∇_kΦ, halved once more by the closing M + Mᵀ. It
  runs inside the same fixed-order bins, so thread-count invariance holds
  unchanged. A run without τ takes the old code path byte for byte.
- **The gradient** (`xc_nuclear_gradient`, `src/dft/dft_gradient.cpp`). With
  τ = ½ Σ P ∇φ·∇φ, ∂τ/∂R_Aq = −Σ_{μ∈A} Σ_k h_{qk,μ} (∇_kΦ P)_μ, where h are
  the AO second derivatives the GGA term already evaluates. Per block it adds
  Σ_k diag(½ w v_τ) h_qk ∘ (∇_kΦ P) to the matrix whose column sums are the
  basis-function-motion term and whose row sums are the grid-point-motion
  term. The grid-weight term needs nothing new, since it uses the energy
  density. No CPHF is needed: τ is a functional of P and the KS energy is
  variational. An earlier scope claimed τ "depends on occupied MO gradients,
  not just P"; its own formula shows otherwise.
- **Hybrids** need nothing new. The exact-exchange queries read libxc's
  mixing data, not the family, so meta-GGA hybrids take the existing global
  and range-separated paths.
- **Refusals.**
  - `validate_meta_gga_support` (`src/dft/driver.cpp`) refuses every
    workflow except single points, gradients, geomopt and frequencies,
    before the SCF starts. The last three also have to pass
    `validate_qualified_meta_gga_grid`.
  - `validate_functional_compatibility` (`xc_grid.cpp`) refuses Laplacian
    (`needs_laplacian()`) and VV10 (`has_vv10()`) functionals at the first
    XC evaluation.

## Evidence: energies

**Agreement with PySCF.**
- Reference: PySCF 2.15.0 (libxc 7.1.2), Planck's GBS files and CODATA 2018
  Bohr, symmetry off. The script is `tests/pyscf/meta_gga_references.py`.
- Functionals: r2SCAN, TPSS, M06-L, M06-2X, M11, r2SCAN0, TPSSh.
- Systems: water (RKS), C1 H2O2 (RKS), water cation (UKS), all 6-31G\*.
- Grids: both codes on the same grid each time, so grid error cancels.

| Grid | PBE control, 3 systems | 7 meta-GGAs × 3 systems |
|---|---|---|
| Unpruned 150 × 590 | ≤ 2.7e-11 Eh | ≤ 4.8e-11 Eh |
| Default `pyscf-nwchem-2.13@fine` (= PySCF level 5, point for point) | ≤ 4.5e-11 Eh | ≤ 4.4e-11 Eh |

The meta-GGAs sit at the GGA control's floor. Planck's libxc pin (`4bd0e1e3`)
and PySCF's libxc 7.1.2 agree on every functional tested.

**Other checks:**
- spherical UKS TPSS equals PySCF `cart=False` (−75.9459008460 Eh);
- symmetry on is 1.4e-13 from symmetry off (water r2SCAN);
- 1 and 4 threads give the same energy to all 14 printed decimals;
- `planck-mpi` at 2 and 3 ranks is ≤ 1.4e-13 from serial (UKS r2SCAN);
- all 84 non-meta core DFT cases pass unchanged.

**Regression cases** (`tests/regression_cases.json`, tag `meta_gga`):
- Energies, core: `water_rks_r2scan_631gd`, `water_rks_r2scan_631gd_symm`,
  `h2o2_rks_m062x_631gd`, `water_rks_m11_631gd`,
  `water_cation_uks_r2scan0_631gd`, `water_cation_uks_m06l_631gd` and
  `water_cation_uks_tpss_631gd_sph`.
- Energies on the default grid, core: `water_rks_r2scan_631gd_default_grid`
  and `water_cation_uks_m06l_631gd_default_grid`.
- Refusals, core: ten `*_rejected` cases. They cover each refused workflow,
  BR89 (Laplacian) and ωB97M-V (VV10).
- MPI, extended: `water_cation_uks_m06l_mpi_grid_smoke`.

## Evidence: gradients

The τ term was first checked on a fixed unpruned 150 × 590 grid, where no
pruning or grid choice can hide an error. Then the regression cases were
pinned on the admitted grid. All cases are C1 H2O2, 6-31G\*:

| Case | vs fourth-order energy FD (150 × 590) | vs PySCF analytic (150 × 590) |
|---|---|---|
| RKS r2SCAN | 6.8e-10 Ha/Bohr | 6.3e-11 Ha/Bohr |
| RKS M06-L | 5.8e-10 | 1.3e-10 |
| RKS M06-2X | 8.8e-10 | 7.6e-11 |
| UKS M06-L, H2O2⁺ | 1.4e-9 | 3.8e-10 |

- The FD check is `tests/dft_gradient_fd.py`, at 1e-3 / 2e-3 Bohr.
- The PySCF reference is PySCF 2.15.0, analytic, with `grid_response` and
  `conv_tol_grad` 1e-9 (`tests/pyscf/meta_gga_references.py`).
- Regression cases (core), on `grid ultrafine`, pinned to PySCF at
  `grids.level 7` (the same grid point for point; 273,780 points against
  PySCF's 273,784, which pads to a multiple of 8): every component to 1e-8.
  They are `h2o2_rks_{r2scan,m06l,m062x}_gradient_631gd` and
  `h2o2_cation_uks_m06l_gradient_631gd`.
- Spherical, core: `h2o2_rks_r2scan_gradient_631gd_sph` and
  `h2o2_cation_uks_m06l_gradient_631gd_sph`, equal to PySCF `cart=False` at
  level 7 to every printed digit.
- Refusals: `water_r2scan_gradient_rejected` (default grid) and
  `water_r2scan_gradient_unpruned_rejected` (unpruned 590 on the default
  radial count). `water_r2scan_{geomopt,freq,geomoptfreq}_rejected` check
  the same grid refusal for the workflows built on the gradient.

**Geometry optimization and frequencies** (extended), water 6-31G\*, `grid
ultrafine`, `geomopt_grad_tol 1.5e-5` (PySCF's `gau_tight`). Frequencies in
cm⁻¹:

| Case | E_opt, Planck / PySCF | Planck (FD of analytic gradients) | PySCF analytic Hessian | PySCF FD of analytic gradients |
|---|---|---|---|---|
| `water_rks_r2scan_geomoptfreq_631gd` | −76.36633807955 / −76.3663380795 | 1718.23 / 3740.21 / 3871.19 | 1718.51 / 3740.19 / 3871.10 | |
| `water_cation_uks_m06l_geomoptfreq_631gd` | −75.95072703509 / −75.9507270351 (at Planck's optimum) | 1505.18 / 3300.02 / 3362.84 | 1489.20 / 3303.67 / 3365.90 | 1505.18 / 3300.02 / 3362.84 |

- **r2SCAN** agrees with PySCF's analytic Hessian to 0.28 cm⁻¹.
- **M06-L** shows a 16 cm⁻¹ gap on the bend, and it is PySCF's.
  - PySCF's analytic Hessian omits the grid-weight response. M06-L feels
    that term; r2SCAN barely does.
  - PySCF's FD of its own analytic gradients, with grid response and
    Planck's 5e-3 Bohr step, reproduces Planck's frequencies to every
    printed digit, so that is the reference.
  - PySCF's geomeTRIC hit its 100-step limit on this case (M06-L grid
    noise), so the energy reference is taken at Planck's optimum.

## The grid

Meta-GGAs are more sensitive to the grid than GGAs, and the default grid was
qualified on GGAs only (`docs/DFT_DEFAULT_GRID_SCOPE.md`).

**Radial and angular size.** The table gives Planck's water 6-31G\* energy
minus its own unpruned 250 × 1202 value, in Eh, on unpruned grids:

| | 75 × 302 | 100 × 434 | 150 × 590 | 200 × 974 |
|---|---|---|---|---|
| PBE | +1.4e-7 | −1.2e-8 | +1.5e-9 | −2.1e-8 |
| r2SCAN | +1.6e-7 | −7.9e-7 | −5.1e-8 | +7.1e-8 |
| M06-L | +7.6e-6 | +1.3e-6 | +2.2e-7 | −3.1e-7 |

**Pruning and orientation.** The next table gives the energy spread over
four rigid rotations of the molecule, in Eh, 6-31G\*.

| Grid | Water, H2O2: M06-L, M06-2X | Water, H2O2: r2SCAN | Water, H2O2: PBE, TPSS | Water⁺ UKS: M06-L, M06-2X | Water⁺ UKS: r2SCAN | Water⁺ UKS: PBE |
|---|---|---|---|---|---|---|
| `@fine`, pruned (default) | ≤ 1.6e-6 | ≤ 2.5e-7 | ≤ 6e-8 | 1.0–1.1e-5 | 2.2e-6 | 2.6e-7 |
| `@ultrafine`, pruned (tight preset) | | | | 1.0–1.1e-5 | 1.7e-6 | 2.6e-7 |
| level-5 radial, unpruned 590 | | | | 5.5e-7 (M06-L) | 1.9e-7 | 1.7e-8 |

The default grid's shift from the 250 × 1202 reference follows the spread:
- Minnesota on the cation: ~9e-6 Eh;
- r2SCAN: up to 3.8e-6 Eh;
- PBE and TPSS: ≤ 2e-7 Eh.

What the energy measurements show:
- **Energy orientation noise comes from the NWChem angular pruning,** which
  `@fine` and `@ultrafine` share. With pruning off at the default radial
  count, the spread drops about 20× for every functional.
- **Minnesota functionals on open shells are the bad case.** On the water
  cation their noise is ~40× the ≤ 2.7e-7 Eh energy noise the default showed
  for GGAs.
- **r2SCAN keeps a constant ~2e-6 Eh offset on level-5 radial shells,**
  pruned or not. It does not depend on orientation, so it comes from the
  radial count.
- **Energies are not at risk.** 1e-5 Eh is 0.006 kcal/mol, and the
  energy gates compare both codes on the same grid.

**Gradient orientation audit.** Gradients behave differently, so they were
measured directly with `tests/dft_grid_orientation_audit.py`: the input
orientation plus three rigid rotations, max |Rᵀg(Rx) − g(x)| in Ha/Bohr,
6-31G\*, 8 threads. Raw rows are in
`tests/benchmarks/dft/grid_orientation/meta_gga_{pruned,unpruned590}.{json,log}`.
The binary used for it had the gradient grid check disabled; that change was
never committed. ✗ fails the default tier (≤ 3e-5); **bold** meets the tight
tier (≤ 1.5e-6), from `docs/DFT_DEFAULT_GRID_SCOPE.md`.

| Fixture | `@fine` (default), 33k pts/atom | `@fine` radial, unpruned 590, 52k pts/atom | `@ultrafine`, 68k pts/atom |
|---|---|---|---|
| H2O2, r2SCAN | 2.2e-6 | 2.4e-6 | **1.2e-6** |
| H2O2⁺ UKS, r2SCAN | 2.9e-6 | 3.6e-6 | 2.0e-6 |
| benzene, r2SCAN | 6.9e-6 | 1.3e-5 | 2.3e-6 |
| H2O2, M06-L | 1.3e-5 | 2.0e-5 | 2.5e-6 |
| H2O2⁺ UKS, M06-L | 1.2e-5 | 3.8e-5 ✗ | 3.9e-6 |
| water dimer, M06-L | 1.2e-5 | 7.1e-6 | 3.6e-6 |
| benzene, M06-L | 4.9e-5 ✗ | 2.8e-5 | 9.8e-6 |
| *GGA, same audit (`@fine`)* | *H2O2 3–5e-7, benzene 1.5e-6* | | |

What the gradient audit shows:
- **The default grid fails** on benzene M06-L, at 32× the GGA benzene
  noise. For GGAs naphthalene doubled benzene's noise, so larger aromatics
  would be worse.
- **Unpruning does not rescue gradients.** At the default radial count, an
  unpruned 590 grid is no better than `@fine`, and it fails the H2O2⁺ M06-L
  case. So gradient noise needs more radial shells as well; the
  energy-noise conclusion above does not carry over to gradients.
- **`@ultrafine` passes the default tier on every fixture.** r2SCAN has at
  least 13× margin; M06-L has 3×, at benzene.
- **No grid meets the tight tier everywhere.** Only r2SCAN on H2O2 at
  `@ultrafine` does.

## Remaining work

### 2. Analytic gradients, geomopt and frequencies: done 2026-12-04

- The gradient, the grid decision (`grid ultrafine`), the spherical gate,
  and geometry optimization and frequencies are done. See "How it works",
  "Evidence: gradients" and "The grid".
- **Long term: a τ-aware pruning rule ("V5"),** so that meta-GGA
  derivatives no longer need the tight preset.
  - Qualify it under the `docs/DFT_GRID_CONVERGENCE.md` protocol, which
    needs step 3's f_XC for its D:f_XC:D observable.
  - Its fixtures must include Minnesota functionals, open shells and
    aromatics: the cases that failed here.
  - Benzene M06-L at 9.8e-6 Ha/Bohr on `@ultrafine` leaves only 3× margin,
    so larger aromatics may need V5 first.

### 3. Response kernel: TDDFT, SOSCF, stability, polarizability

These need the τ second derivatives (`v2tau2`, `v2rhotau`, `v2sigmatau`) in
`src/dft/analytic_hessian.cpp`, which handles LDA and GGA only. Build it only
when meta-GGA excitations, SOSCF or properties are wanted; until then the
refusals stand. Gates, if built:
- PySCF TDA and Casida roots;
- SOSCF reaching the DIIS energy;
- stability λ_min against PySCF;
- the polarizability against `pyscf-properties`.

### 4. VV10 nonlocal correlation

ωB97M-V, B97M-V and ωB97X-V need VV10. It is a separate two-grid integral,
with its own potential and gradient, and it is not specific to meta-GGAs.
Scope it only when those functionals are wanted. `docs/DISPERSION_D3.md`
points here for it.

## Out of scope

- **Laplacian-dependent meta-GGAs,** until one is wanted. ∇²ρ would be the
  trace of `evaluate_ao_hessian_on_grid` contracted with the density, with a
  separate Fock term; neither touches the τ code.
- **Double hybrids with meta-GGA parts.** They would need a new XC-II and
  kernel contract in the double-hybrid gradient (`docs/DH_IMPLEMENTATION.md`).
- **PCM gradients with meta-GGAs:** they wait for step 2 and
  `docs/PCM_GEOMETRY.md`.
- **r2SCAN-3c-style composites.** They also need D4 and a special basis.
