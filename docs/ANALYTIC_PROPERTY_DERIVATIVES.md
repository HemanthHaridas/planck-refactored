# Analytic dipole and polarizability derivatives: what does the analytic Hessian path need to give IR and Raman spectra?

Answered 2026-12-02 (opened as a scope 2026-12-02). Status lives in
`vault/Status/`. It builds on `docs/ANALYTIC_HESSIAN.md`, which built the
analytic RHF Hessian and its nuclear responses U^x, and on
`docs/IR_RAMAN_SPECTRA.md`, which gives IR and Raman from the semi-numerical
Hessian by differencing the analytic dipole and α over its displacements.

## Answer

**IR needs no new solve and Raman needs no second-order one: the nuclear
responses U^x the Hessian already has, three field responses, one new
integral class, and a few batched integral passes.**

- **IR** needs the dipole derivatives (atomic polar tensors) ∂μ_k/∂x.
  They come from the first-order densities dP^x the Hessian assembly already
  forms, plus the nuclear derivatives of the dipole integrals.
- **Raman** needs ∂α_ab/∂x = −∂³E/∂F_a∂F_b∂x. By Wigner's 2n+1 rule an SCF
  third derivative needs only first-order responses: U^x, and the three
  field responses U^a in one block solve. The new integral work is one
  derivative-ERI pass over the three field densities and one batched Fock
  pass. None of the 9U second-order responses U^{ax} is solved.

Every frequency run with `hessian analytic` (or the default `hessian auto`
where it applies) prints IR intensities. With `raman .true.` it also prints
Raman activities and depolarization ratios: static, or from α(ω) with
`laser_wavelength` (`docs/ANALYTIC_DYNAMIC_RAMAN.md`). RHF, Cartesian or
spherical, with ECPs, with symmetry, under MPI and under RI-JK.

| Fixture | IR vs semi-numerical | Raman vs semi-numerical | ∂μ/∂x two routes | ∂α_ab − ∂α_ba |
|---|---|---|---|---|
| C1 H2O2 / Cartesian 6-31G\* | 1.0e-3 km/mol (of 175) | 5.9e-4 Å⁴/amu (of 79) | 4.9e-10 | 2.7e-10 |
| C1 H2O2 / spherical 6-31G\* | 9.9e-4 (of 173) | 6.0e-4 (of 78) | 4.6e-10 | 5.4e-11 |
| CH4 / Td, symmetry fill | 1.9e-4 (of 41) | 4.0e-4 (of 136) | 1.4e-11 | 2.2e-12 |
| C1 CH3I / def2-SVP, iodine ECP | 8.7e-4 (of 62) | 1.4e-3 (of 138) | 8.9e-10 | 3.4e-10 |

The semi-numerical values carry their step error, about 1e-5 relative,
and the differences above are that error. The ∂μ/∂x column is an exact
check with no step error (below). The ∂α_ab − ∂α_ba column was exact for
the earlier V_vo derivation. The Lagrangian form that replaced it is
symmetric by construction, so that metric now reads ~0.

## How it works

All of it is `property_derivatives` in `src/freq/analytic_hessian.cpp`,
called from the Hessian assembly with the quantities it has already built.
Conventions are Planck's: H_core gains +Σ F_k d^k with d^k = ⟨μ|r_k|ν⟩
about the origin, μ = −∂E/∂F = Σ Z R − tr(P d), and α_ab = −∂²E/∂F_a∂F_b.

### Dipole derivative integrals

`_compute_dipole_first_derivatives` (`src/populations/multipole.cpp`) gives
∂d^k/∂x for every k and x as Cartesian AO matrices. The dipole integral is a
product of 1D Obara–Saika moments, and the bra-centre derivative shifts one
direction's 1D factor:

    ∂/∂A_q → 2α M(l_q + 1) − l_q M(l_q − 1).

The ket centre follows from translational invariance. Moving A, B and the
origin together leaves the integral unchanged, and ∂/∂O_q = −δ_kq S, so

    ∂/∂B_q = −∂/∂A_q + δ_kq S.

The 1D moment table was widened to l_A = MAX_L + 1 for the raised bra.

### The field responses

L U^k = −d^k_vo, for the three directions in one block solve on the same
operator L the nuclear CPHF uses: L X = (ε_a − ε_i) X_ai +
[G(2(C_v X C_oᵀ + transpose))]_ai. This gives the response density
P^k = 2(C_v U^k C_oᵀ + transpose) and α_ab = −tr(P^a d^b) = 4 U^a·L U^b.
The solve shares `solve_cphf_block` with the nuclear CPHF.

### The dipole derivatives, two ways

    nuclear route:  ∂μ_k/∂x = Z_A δ_{k,dir} − tr(P ∂d^k/∂x) − tr(dP^x d^k)
    field route:    ∂μ_k/∂x = Z_A δ_{k,dir} − tr(P ∂d^k/∂x) − tr(P^k F^x) + tr(W^k S^x)

Here W^k = ∂W/∂F_k = 2(C_v U^k ε_o C_oᵀ + transpose) + 2 C_o F̄^k_oo C_oᵀ,
and F̄^k = Cᵀ(d^k + G[P^k])C. The nuclear route uses the solved columns,
with images by symmetry. The field route is the derivative of the gradient
in a field and needs no U^x, so it covers every column directly. The two
routes share no response terms, so their agreement (≤ 9e-10 on every
fixture) proves the APT. The field route is the one reported.

### The polarizability derivatives (2n+1)

∂α_ab/∂x is the derivative of the response Lagrangian of α, at fixed field
responses, along the nuclear orbital response U^x. That needs U^x and the
three field responses only, and no second-order solve. The derivation and
its evidence are in `docs/ANALYTIC_DYNAMIC_RAMAN.md`. It covers α(ω) at a
laser frequency, and the static case is its ω = 0 limit.

It replaced an earlier static-only derivation. That one differentiated the
vo stationarity condition in F_a and x (L V_vo = −R^{ax}) and used the
symmetry of L to avoid the solve for V_vo. Before it was deleted the two
agreed to within its own a↔b asymmetry (≤ 3.4e-10). That asymmetry column
in the table above is the old derivation's; the Lagrangian form is
symmetric by construction.

**Symmetry and MPI.** The α rows are built for the symmetry-unique atoms'
columns and filled for the images with `property_transform` (α → R α Rᵀ),
shared with the semi-numerical Hessian. Every integral pass is either a
fused-loop Fock build or the striped derivative pass, both split over MPI
ranks.

## Cost

C1 cyclohexane / 6-31G (18 atoms), whole frequency run, 1 rank × 8
threads, idle machine:

| Run | Time |
|---|---|
| analytic Hessian, before IR | 20.2 s |
| analytic Hessian with IR (now the default) | 24.3 s |
| the same with `raman` | 28.3 s |
| semi-numerical Hessian with IR | 135.8 s |

IR adds the field solve, the dipole-derivative integrals and the field
route's contractions, about 4 s. Static Raman adds about 4 s more: one
derivative-integral pass over the three field densities, one batched Fock
pass with 3 × (3U) channels, and the dense MO algebra per (column, field).
Semi-numerical Raman instead repeats a polarizability solve at every
displaced geometry (1.7× a semi-numerical frequency run on water,
`docs/ANALYTIC_HESSIAN.md`).

## Validation

| Gate | What it checks | Result |
|---|---|---|
| `h2o2_rhf_analytic_ir_raman_631gd`, `ch4_rhf_analytic_ir_raman_631gd_symm`, `ch3i_rhf_analytic_ir_raman_def2svp_ecp` | every IR intensity and Raman activity against the semi-numerical run of the same input, atol 5e-3; `dipole_derivative_interchange` ≤ 1e-8 (exact), `alpha_derivative_asymmetry` ≤ 1e-8 (now ~0 by construction) | pass |
| analytic vs semi-numerical IR and Raman | the four fixtures in the table above | ≤ 1.4e-3, the step error |
| `water_rhf_analytic_raman_532nm_631gd`, `h2o2_rhf_analytic_raman_532nm_631gd`, `h2o2_rhf_rijk_analytic_raman_532nm_631gd` | Raman at 532 nm against the semi-numerical run of the same input (`docs/ANALYTIC_DYNAMIC_RAMAN.md`) | pass |

The semi-numerical IR and Raman are themselves pinned to an analysis built
from PySCF quantities (`docs/IR_RAMAN_SPECTRA.md`). The installed
`pyscf-properties` 0.1.0 has no analytic IR or Raman module, so there is no
direct external reference for the analytic values.

## Ruled out, with reasons

- **Solving the second-order responses U^{ax}.** That is 9U extra CPHF
  columns, and the 2n+1 rule makes them unnecessary.
- **Finite differences of the analytic α over the displacements.** That is
  the semi-numerical Raman, and it brings back the displaced SCFs the
  analytic Hessian removed.
- **Field finite differences of analytic gradients.** Planck has no
  gradient in a finite field, and it would add six gradient runs plus their
  step error.

## Not done

- Nothing within this scope. Raman at a laser wavelength, once listed here,
  is answered in `docs/ANALYTIC_DYNAMIC_RAMAN.md`.

## Not in this scope

- UHF, RKS and UKS. Each follows its analytic Hessian, which does not exist
  yet. KS Raman would also need the third XC derivative (k_xc).
- ROHF, PCM and RI-JK, beyond what the analytic Hessian supports.
- Correlated IR (MP2, double hybrids). Their dipole is the relaxed one,
  which is a separate Z-vector problem (`docs/IR_RAMAN_SPECTRA.md`).
- Resonance Raman (damped, complex-ω response).
