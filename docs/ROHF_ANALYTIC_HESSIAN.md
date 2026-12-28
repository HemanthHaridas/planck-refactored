# The analytic ROHF Hessian

How does Planck compute the analytic ROHF Hessian, and how do we know it is
right? (Open Work §1 step 3, item 12's ROHF entry; landed 2026-12-28.)

## Short answer

It is the derivative of the ROHF gradient, which Planck already computes
exactly and pins to PySCF:

    E^x = tr(h^x P) + ½ (μν|λσ)^x Γ − tr(S^x W),   W = Pα Fα Pα + Pβ Fβ Pβ.

Along a nuclear coordinate y the stationary ROHF solution moves by the
common-orbital response C^y = C U^y, with U^y = κ^y − ½ S^y_mo. κ^y is
antisymmetric and nonzero only in the three nonredundant blocks
(closed→open, closed→virtual, open→virtual). Rotations inside the closed,
open or virtual space change neither Pσ nor W, so the −½ S^y choice there is
free. Then

    H_xy = E^{xy}|_(P, W fixed) + V_nn^{xy} + Σσ tr(F^x_σ dPσ^y) − tr(S^x W^y),

    dPσ^y  = C (U^y nσ + nσ U^yᵀ) Cᵀ                     (nσ the 0/1 spin occupations)
    W^y    = Σσ [dPσ^y Fσ Pσ + Pσ Fσ dPσ^y + Pσ (F^y_σ + Gσ[dP^y]) Pσ]
    Gσ[dP] = J[dPα + dPβ] − K[dPσ]
    F^x_σ  = h^x + G^x_σ[P]                              (derivative integrals, fixed P)

**κ^y.** The ROHF orbital gradient is g_pq = Σσ 2(nσ_q − nσ_p) F̃σ_pq,
with F̃σ = Cᵀ Fσ C (the static ROHF polarizability uses the same rule with
Fσ → D). Its total y-derivative at κ = 0, in the frame C(1 − ½ S^y), is

    b^y_pq    = Σσ 2(nσ_q − nσ_p) [Cᵀ (F^y_σ + Gσ[dPσ^{S,y}]) C − ½ (S^y F̃σ + F̃σ S^y)]_pq,
    dPσ^{S,y} = −½ C (S^y nσ + nσ S^y) Cᵀ.

Stationarity, 2A κ^y + b^y = 0, gives **A κ^y = −½ b^y**, where A is
`OrbitalHessian::rohf` (½ ∂²E/∂κ²). All 3N right-hand sides go through one
block solve.

No orbital energies appear anywhere.

## Why the UHF assembly could not be reused

The RHF/UHF response in `analytic_rhf_hessian` is PySCF's `hess_elec`. It is
built on orbital energies: the ε-weighted density `D1e`, the `esum` term of
`e1`, and the `−e_i S^x_ai` right-hand side. These are only correct when the
orbitals diagonalize their own spin Fock. ROHF orbitals diagonalize the
effective Roothaan Fock, so Cᵀ Fσ C has off-diagonal blocks. Forcing ROHF
into that assembly would need a non-canonical rewrite of every ε term. The
gradient-derivative form above needs none of them, so ROHF has its own
assembly.

## Where it lives

All of it is in `src/freq/analytic_hessian.cpp`.

- `analytic_rohf_hessian`: the right-hand sides (one batched G pass on
  dPσ^{S,y}), the block solve on `OrbitalHessian::rohf`, the full U^y and
  dPσ^y (one more batched G pass), the explicit terms, the response sum, and
  IR. `analytic_rhf_hessian` calls it for an ROHF reference, after it has
  chosen the symmetry-unique columns.
- `spin_derivative_focks`: S^x and the per-spin F^x_σ, taken out of the UHF
  response so UHF and ROHF share one builder rather than two copies.
- Explicit terms, the same calls the UHF Hessian makes:
  `_compute_1e_hessian(P, W)`, `_compute_eri_hessian(Pα, Pβ)`,
  `_compute_ecp_hessian(P)`, `nuclear_repulsion_hessian`. W is built in the
  working basis and lifted to Cartesian once, as `compute_rohf_gradient`
  does. Lifting its factors separately is wrong in a spherical basis (vault
  "Gradients and GeomOpt", spherical ROHF).
- Symmetry: the response is solved only for the symmetry-unique atoms.
  `fill_symmetry_images` fills in the other columns, which is valid because
  every term is covariant.
- IR comes from the nuclear route only:
  ∂μ_k/∂y = Z_y δ − tr(P d_k^y) − tr(d_k Σσ dPσ^y).
  There is no field-route cross-check, so `dipole_interchange` is −1 and the
  log omits that line.
- Refusals (`analytic_hessian_input_refusal`, `response_refusal`): ROHF Raman
  (it needs the ROHF (A − B), §1 step 6), ROHF RI-JK (the fitted ERI Hessian
  twin is RHF only) and ROHF PCM (there is no ROHF PCM SCF). Everything else
  takes the analytic Hessian under `hessian auto`. Every HF workflow that
  needs a Hessian gets it through `compute_method_hessian`
  (`src/hf_driver.cpp`): frequency and geomopt+frequency runs, imaginary-mode
  following, and the starting Hessian of `tsopt`/`tsirc`.

## How we know it is right

PySCF 2.15 has no ROHF Hessian (`pyscf.hessian` covers rhf, uhf, rks and
uks). It does have the ROHF analytic gradient (`pyscf.grad.rohf`), which the
ROHF gradient gates already pin Planck to. So the reference is five-point
central differences of that gradient (`tests/pyscf/rohf_hessian_references.py`):
h = 1e-3 Bohr, init_guess `1e`, conv_tol 1e-13, displaced SCFs warm-started
from the reference density. The script also checks that PySCF and Planck
reached the same ROHF energy.

| Gate | max element difference, Ha/Bohr² (reference at h vs h/2) |
|---|---|
| Singlet ROHF vs RHF analytic, C1 H2O2 / 6-31G* | 7.8e-11; IR identical to every printed digit |
| OH / STO-3G vs PySCF FD | 3.1e-8 (3.4e-8) |
| C1 water⁺ / 6-31G vs PySCF FD | 1.6e-7 (8.6e-8) |
| C1 water⁺ / spherical 6-31G* vs PySCF FD | 1.1e-7 (1.1e-7) |
| C1 CH3 / 6-31G* vs PySCF FD | 1.0e-8 (1.1e-8) |
| Spherical water⁺ vs Planck semi-numerical | 3e-5; frequencies ≤ 0.1 cm⁻¹, IR ≤ 4.3e-3 km/mol |
| C2v water⁺, symmetry on (2 of 3 atoms solved) vs off | frequencies 1.7e-10 cm⁻¹, IR 1.5e-11 km/mol |

- **The Planck–PySCF difference is the reference's error.** It grows when h
  shrinks, as the reference's own asymmetry does (SCF noise / h). The gates
  therefore sit at atol 5e-7 per element.
- **The singlet limit tests the scale.** It reduces the ROHF code to the RHF
  Hessian, which checks the ½ in A κ = −½ b and the occupations.
- **A mutation of that ½ is caught.** Changing it to ¼ fails both the OH and
  the CH3 gates.
- **The semi-numerical gap is its own step error.** The RHF semi-numerical
  Hessian is 8e-6 to 2e-5 off PySCF's analytic one in the same way.

Regression cases:
- `{oh,water_cation,ch3}_rohf_analytic_hessian_*`: every element against the
  PySCF differences; the spherical water cation also checks IR against the
  semi-numerical run.
- `water_cation_rohf_analytic_hessian_spherical_631gd_symm`: symmetry on.
- `oh_rohf_freq_sto3g` and `h2o_cation_rohf_spherical_freq_631gd`: they now
  run analytic and keep their PySCF pins. OH's stretch moved from 4597.73 to
  4597.66 cm⁻¹, PySCF's value.
- `oh_rohf_freq_sto3g_seminumerical`: keeps the semi-numerical ROHF path
  covered.

The UHF, RKS and UKS Hessian gates pass unchanged at their 5e-9 tolerance
after the `spin_derivative_focks` extraction, which moved code without
changing its operations. They were not log-gated bitwise.

**Not gated:** an ECP radical, and MPI. Both run through code the UHF Hessian
shares (`_compute_ecp_hessian`, the batched Fock builds), which is gated for
UHF.

## Not covered

- ROHF Raman and the dynamic polarizability: they need the ROHF (A − B), §1
  step 6.
- ROHF with RI-JK: it needs a fitted open-shell ERI Hessian, which UHF lacks
  too.
- ROMP2 Hessians: correlated frequencies stay semi-numerical.
