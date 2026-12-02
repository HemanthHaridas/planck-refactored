# Analytic dipole and polarizability derivatives: what does the analytic Hessian path need to give IR and Raman spectra?

Scope, open. Status lives in `vault/Status/`. It builds on
`docs/ANALYTIC_HESSIAN.md`, which built the analytic RHF Hessian and
its 3N nuclear response U^x, and on `docs/IR_RAMAN_SPECTRA.md`, which gives
IR and Raman from the semi-numerical Hessian by differencing the analytic
dipole and α over its displacements.

## Answer so far

**IR comes almost free; Raman costs one field solve and a few integral
passes, with no second-order response.**

- **IR** needs the dipole derivatives (atomic polar tensors)
  ∂μ_a/∂x. Those take U^x, which the Hessian has already solved, and one
  new integral set: the nuclear derivatives of the dipole integrals.
  There is no new linear solve.
- **Raman** needs ∂α_ab/∂x = −∂³E/∂F_a∂F_b∂x. By Wigner's 2n+1 rule an SCF
  third derivative needs only first-order responses: U^x, already solved,
  and the three field responses U^a, which the polarizability already solves
  in one block solve. The new integral work is one derivative-ERI pass over
  the three field response densities, plus one batched Fock pass. Nothing
  needs the 9N second-order responses U^{ax}.

Today `hessian analytic` prints no intensities and refuses `raman`
(`compute_analytic_hessian`). This scope removes both refusals for RHF.

## What exists

| Piece | Where | Used for |
|---|---|---|
| U^x for the symmetry-unique atoms' coordinates, S^x, F^x | `solve_nuclear_response` | both |
| First-order density dP^x = 2(D1 + D1ᵀ), including the oo block | `analytic_rhf_hessian` (built for the assembly) | IR |
| Dipole integrals ⟨μ\|r_a\|ν⟩ | `_compute_multipole_matrices` | both |
| Field responses U^a, block solve (static and α(ω)) | `polarizability_from_response`, `static_response_solver`, `frequency_response_solver` | Raman |
| Derivative Fock G^x[P], one channel | `_compute_derivative_fock` | Raman (step 3 widens it to several channels) |
| Batched Fock builds over many densities | `SCF::fock_batch` | Raman |
| Symmetry images of property columns | `fill_symmetry_images` with `property_transform` | both |
| Intensities from dp/dx | `vibrational_intensities` | both, unchanged |

`vibrational_intensities` reads `HessianResult::property_derivatives`
(rows μ, then α in xx, xy, xz, yy, yz, zz; columns 3N). The analytic path
only has to fill the same matrix, and every printed number downstream stays
the same code.

## The dipole derivative

With Planck's field convention (H_core gains +Σ F_a ⟨μ|r_a|ν⟩, so
μ = −∂E/∂F),

    ∂μ_a/∂x = Z_A δ_{a,dir(x)} [x on atom A]
              − Σ_μν P_μν ∂⟨μ|r_a|ν⟩/∂x − Σ_μν dP^x_μν ⟨μ|r_a|ν⟩.

- The nuclear term is the nuclear charge on the displaced atom's own
  component.
- The second term holds P fixed and differentiates the integral. The
  operator's origin does not move with the atoms, so translational
  invariance does not remove a centre. For x on the bra centre A or the ket
  centre B, apply the AM shift rule to that centre. ∂_A + ∂_B of ⟨μ|r_a|ν⟩
  equals δ_ab S_μν, not zero, and serves as a structural check.
- The third term is the relaxation through U^x. dP^x is the density the
  Hessian assembly already forms.

**Cross-check by interchange.** The same mixed derivative follows from the
field side, −∂²E/∂x∂F_a: the field response U^a contracted with F^x and S^x.
That route uses different pieces, and equality to ~1e-9 is a strong gate.
It needs U^a, so it comes into play once the Raman steps solve U^a anyway.

## The polarizability derivative

α_ab = −tr(d^a P^b), with P^b the field-response density. Differentiating it
directly needs P^{b,x}, the second-order response. The 2n+1 rule removes it:
the a-response equation is the same orbital Hessian equation, so
tr(d^a P^{b,x}) becomes contractions of first-order quantities with the
derivative of that operator. The terms, for each pair (a, b) and coordinate
x, are:

1. The dipole derivative integrals against the field-response densities:
   tr(∂d^a/∂x · P^b) + (a ↔ b).
2. The derivative orbital Hessian (A + B)^x between U^a and U^b. Its parts
   are F^x and S^x in the MO basis (ε^x, plus the U^x rotation of the Fock
   matrix), and the derivative ERIs contracted with two response
   densities: tr(D^b G^x[D^a]). That last part is
   `_compute_derivative_fock` with D^a as its density, one channel per field
   direction.
3. The U^x rotation of the response quantities: terms of the form
   tr(D^b G[C U^x … U^a C]) and the U^x rotation of d^a in the MO basis.
   Their densities go through one `SCF::fock_batch` with a channel per
   (x, a), that is 3 × 3U channels.

Step 4 derives the closed expression for RHF. Frisch, Yamaguchi, Gaw,
Schaefer and Binkley, J. Chem. Phys. 84, 531 (1986), give it for analytic
Raman intensities from SCF wavefunctions; Yamaguchi et al., *A New
Dimension to Quantum Chemistry* (1994), give the general SCF third
derivatives. The derivation is checked term by term against finite
differences, never accepted from the paper alone (the convention traps are
the ½ in −½K and the sign of the field term).

**Dynamic α(ω)** (`laser_wavelength`). The field response becomes the pair
(X, Y) from (A + B) and (A − B), and the derivative operator gains
(A − B)^x. That is the derivative exchange alone on the antisymmetric
response densities: a K-only channel of `_compute_derivative_fock` with an
antisymmetric density. The batched Fock pass already gates raw K of an
antisymmetric density (`check_batch_builders`); the derivative accumulator
needs the same gate. 2n+1 still holds at ω ≠ 0 (the quasienergy
formulation), so this is again first-order quantities only.

## Steps

| Step | Piece | Gate |
|---|---|---|
| 1 | `_compute_dipole_first_derivatives` (`os.cpp`): ∂⟨μ\|r_a\|ν⟩/∂x, 3 × 3N matrices | five-point FD of the dipole integrals; ∂_A + ∂_B = δ_ab S |
| 2 | APT on the analytic path; IR intensities on every `hessian analytic` run; columns of the unique atoms only, images by `fill_symmetry_images` | five-point FD of the analytic dipole over geometry (C1 H2O2 / 6-31G\*); IR equals the semi-numerical run's within its step error; symmetry on = off |
| 3 | `_compute_derivative_fock` over several channels (k densities, k × 3N outputs, one integral pass) | one channel bitwise equal to today's; each channel equal to its own single-density call |
| 4 | Static ∂α/∂x by 2n+1 (U^a from the block solve); `raman` allowed with `hessian analytic` | FD of the analytic α over geometry; Raman activities and depolarization equal the semi-numerical run's within its step error; the interchange check of step 2 |
| 5 | α(ω) derivatives (`laser_wavelength`): the (A − B)^x K-only antisymmetric channel | K-only derivative channel of an antisymmetric density against FD; FD of α(ω) over geometry; cross-sections equal to the semi-numerical run's |
| 6 | Spherical, by the analytic Hessian's lift (`to_working`, `to_cartesian`), once its step 11 has landed | the step 2 and 4 gates in the spherical 6-31G\* basis |

Steps 1–2 stand on their own and give IR. Steps 3–5 give Raman.

**References.** The installed `pyscf-properties` (0.1.0) has no analytic IR
or Raman module, only static and dynamic α. The external anchor is
indirect: the semi-numerical IR and Raman are already pinned to an analysis
built from PySCF quantities (≤ 5.2e-5 km/mol, ≤ 1.4e-5 Å⁴/amu,
`docs/IR_RAMAN_SPECTRA.md`). The analytic values must agree with them
within the semi-numerical step error, and with Planck-only five-point finite
differences much more tightly. If a newer `pyscf-properties` ships an
infrared or Raman module, it becomes the direct reference.

## Cost (expected; measure in step 4)

- **IR:** one nb² × 3 × 3N contraction and the dipole derivative integrals,
  small next to the Hessian's 1e terms.
- **Raman:** one block solve with three right-hand sides, about one static
  α (RHF water 6-31G\*: a fraction of the 0.14 s analytic frequency run).
  Add one derivative-ERI pass with three channels, about the cost of
  `_compute_derivative_fock` (0.032 s on H2O2 / 6-31G\*), and one batched
  Fock pass with 9U channels. The scatter cost grows with the channel count.
  On a large molecule that pass is the one to watch, and it can be split
  into several passes of fewer channels if the per-quartet scatter
  dominates.
- The target: analytic Raman below 1.5× an analytic frequency run.
  Semi-numerical Raman today is 1.7× a semi-numerical frequency run, which
  is itself 4–12× slower than the analytic one.

## Ruled out, with reasons

- **Solving the second-order responses U^{ax}.** That is 3 × 3U extra CPHF
  columns, and the 2n+1 rule makes them unnecessary.
- **Finite differences of the analytic α over the Hessian's
  displacements.** That is the semi-numerical Raman, and it brings back the
  displaced SCFs the analytic Hessian removed.
- **Field finite differences of analytic gradients.** Planck has no
  gradient in a finite field (`docs/IR_RAMAN_SPECTRA.md` step 1 refuses it),
  and it would cost six gradient runs plus their step error.

## Not in this scope

- UHF, RKS and UKS. Each follows its analytic Hessian, which does not exist
  yet. KS Raman would also need the third XC derivative (k_xc) in term 2.
- ROHF, PCM, ECP and RI-JK beyond what the analytic Hessian supports.
- Correlated IR (MP2, double hybrids). Their dipole is the relaxed one,
  which is a separate Z-vector problem (`docs/IR_RAMAN_SPECTRA.md`).
- Resonance Raman (damped, complex-ω response).
