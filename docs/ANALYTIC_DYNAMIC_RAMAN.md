# How does the analytic RHF Hessian give Raman activities at a laser wavelength?

Answer doc. Piece C of `docs/FREQUENCY_CLOSURE_SCOPE.md` (Open Work item 7).
Builds on `docs/ANALYTIC_PROPERTY_DERIVATIVES.md` (analytic IR and static
Raman) and `docs/RI_JK_HESSIAN.md` (the analytic Hessian under RI-JK).

## Answer

**Differentiate the response Lagrangian of α(ω), written in AO-invariant
form, along the nuclear orbital response U^x the Hessian already has. This
needs first-order quantities only (2n+1). One formula covers ω ≥ 0, and it
also replaces the static Raman's earlier "V_vo" derivation.**

`raman .true.` with `laser_wavelength` runs on the analytic Hessian under
`hessian analytic` and the default `hessian auto`. It gives Raman activities,
depolarization ratios and Stokes cross-sections from α(ω). This covers RHF,
Cartesian or spherical, with symmetry, under MPI, and under RI-JK.

The new pieces:
- the dynamic field responses (U^a, W^a), from the pair solve
  `Properties::solve_frequency_response`;
- raw K^x of an antisymmetric density. Both derivative Fock builds now take
  `FockChannel`s: `_compute_derivative_fock` and `build_ri_derivative_fock`.

Everything else the Hessian already builds: U^x, F̄^x, S^x, the dipole
derivative integrals, and G^x of symmetric densities.

| Analytic vs semi-numerical, 532 nm | Activities (Å⁴/amu) | IR (km/mol) | Depolarization | Cross-sections (1e-30 cm²/sr) |
|---|---|---|---|---|
| water, Cartesian 6-31G* | 5.5e-4 (of 67) | 8.0e-4 | 6.9e-6 | 1.5e-5 (of 0.35) |
| C1 H2O2, spherical 6-31G* | 8.2e-4 (of 85) | 9.9e-4 | 6.3e-6 | 8.5e-5 (of 2.4) |
| C1 H2O2, RI-JK (def2-universal-JKFIT) | 8.2e-4 (of 85) | 9.9e-4 | 6.3e-6 | 8.5e-5 (of 2.4) |

The differences are the semi-numerical step error, as for static Raman. The
water semi-numerical values are pinned to pyscf-properties
`polarizability_with_freq` at every displacement, so the analytic values
are tied to PySCF through them.

## The math

Conventions as in `src/populations/polarizability.h`:
- L = (A + B) acts as L X = Δε X + [G(2(M + Mᵀ))]_vo, with M = C_v X C_oᵀ
  and G = J − ½K.
- (A − B) acts as (A − B) X = Δε X − [K(M − Mᵀ)]_vo, with raw K.
- The dynamic response pair is

      (A + B) U^a − ω W^a = −d^a_vo,   (A − B) W^a − ω U^a = 0,

  that is, M(ω) z^a = (−d^a_vo, 0) with z = (U, W) and the symmetric
  M(ω) = [[A + B, −ω], [−ω, A − B]].
- α_ab = −4 d^a_vo·U^b. At ω = 0, W = 0 and U is the static response.

**The Lagrangian.** α_ab is the stationary value of

    Λ_ab = 4 [ −d^a_vo·U^b − d^b_vo·U^a − T₊ − T₋ + ω (U^a·W^b + W^a·U^b) ],
    T₊ = U^a·(A + B) U^b,   T₋ = W^a·(A − B) W^b.

At the solution z^aᵀ M z^b = −d^b·U^a, so Λ = −4 d^a·U^b. Λ is stationary in
z^a and z^b. It is not stationary in the reference orbitals C, which is
where U^x enters.

**AO-invariant form**, with P = 2(D + Dᵀ), A = D − Dᵀ, D = C_v z C_oᵀ and
F̃ = Cᵀ F C:

    d^a_vo·U^b = tr(d^a Dᵇᵀ)
    T₊ = Δε(U^a, U^b) + ¼ tr(P^a G[P^b])
    T₋ = Δε(W^a, W^b) + ½ tr(A^a K[A^b])
    Δε(X, Y) = tr(Xᵀ F̃_vv Y) − tr(X F̃_oo Yᵀ)

The Δε terms use the full F̃_oo and F̃_vv blocks, so they hold in a
non-canonical basis as well.

**Differentiate at fixed amplitudes, with C(x) = C(1 + U^x).** U^x is the
Hessian's nuclear response, with U^x + U^xᵀ = −S^x_MO, so the orbitals stay
orthonormal. Then:
- the ω terms are vo dot products in an orthonormal basis, so they do not
  change;
- because Λ is stationary in z, the choice of the oo and vv blocks of U^x
  does not matter.

The code uses U^x_vv = −½ S^x_vv. With Š and Ă the MO-basis P/2 and A, and
G̃ = Cᵀ G[P] C, K̃ = Cᵀ K[A] C:

    ∂(d^a·U^b)        = [Cᵀ ∂d^a C + U^xᵀ d^a_MO + d^a_MO U^x]_vo · U^b
    ∂F̃                = Cᵀ(F^x + G[dP^x]) C + U^xᵀ ε + ε U^x
    ∂ ¼ tr(P^a G[P^b]) = ¼ tr(P^a G^x[P^b]) + tr(U^x Š^a G̃^b) + tr(U^x Š^b G̃^a)
    ∂ ½ tr(A^a K[A^b]) = ½ tr(A^a K^x[A^b]) + tr(U^x Ă^a K̃^b) + tr(U^x Ă^b K̃^a)

    ∂α_ab/∂x = 4 [ −∂(d^a·U^b) − ∂(d^b·U^a) − ∂T₊ − ∂T₋ ]

G^x and K^x are the explicit derivative two-electron builds at fixed density.
J of an antisymmetric density vanishes, and so does its derivative, so the
only new integral term is ½ tr(A^a K^x[A^b]).

## How it is built

All of it is the Raman block of `property_derivatives`
(`src/freq/analytic_hessian.cpp`):
- **Responses.** At a laser frequency, U^a and W^a come from
  `solve_frequency_response` on `scf_response_pair`, the SCF's own (A + B)
  and (A − B). `frequency_response_solver` uses the same two functions.
  Static Raman reuses the IR field responses, with W = 0.
- **Two-electron terms.** One `fock_batch` gives G[P^a] and K[A^a] for the
  three fields. One derivative pass gives G^x[P^a] and K^x[A^a] for every
  solved column: `derivative_fock` on channels, exact or fitted.
- **Per solved column** x: ∂F̃, the three ∂d_vo, and the 3 × 3 matrix
  ∂α_ab/∂x from the formula above.
- **Symmetry and MPI** as for the static Raman: the α rows are built for
  the symmetry-unique atoms' columns and filled for the images by
  `property_transform`. The Fock and derivative passes stripe over ranks.

**The derivative Fock on channels.** {Pj, cj, Pk, ck} gives
cj J^x[Pj] + ck K^x[Pk].
- **Exact** (`_compute_derivative_fock`): its orbit accumulator already
  handled any Pk, so only the interface changed.
- **Fitted** (`build_ri_derivative_fock`): the J part comes from Pj and is
  skipped when Pj is null. K^x is assembled as M + s Mᵀ − (N + s Nᵀ), with
  s = ±1 the parity of Pk. A Pk that is neither symmetric nor antisymmetric
  is refused.

## Evidence

**ω = 0 against the earlier derivation.** Before the old static block was
deleted, both ran side by side:

| Fixture | Lagrangian vs V_vo derivation (a.u.) | V_vo derivation's own a↔b asymmetry |
|---|---|---|
| H2O2 Cartesian 6-31G* | 2.5e-10 | 2.7e-10 |
| H2O2 spherical 6-31G* | 7.9e-11 | 5.4e-11 |
| CH4 Td, symmetry fill | 3.7e-11 | 2.2e-12 |
| CH3I def2-SVP, iodine ECP | 2.7e-10 | 3.4e-10 |
| H2O2 RI-JK, spherical | 7.9e-11 | 5.4e-11 |

These are two independent derivations, and they agree to within the old
formula's own noise.

**K^x of an antisymmetric density**, against a five-point FD at fixed
density:

| Gate | Error (max element) | K^x + K^xᵀ |
|---|---|---|
| `planck-hessian-terms`, exact | 8.4e-13 (0.46) | 6.7e-17 |
| `planck-ri-jk-hessian-fd`, cc-pVDZ / cc-pVDZ-RIFIT | 2.0e-11 (0.32) | 0 |
| the same, spherical 6-31G* / def2-universal-JKFIT | 5.5e-12 (0.23) | 0 |

**Dynamic case:** the table under Answer. The regression cases are
`water_rhf_analytic_raman_532nm_631gd`, `h2o2_rhf_analytic_raman_532nm_631gd`
and `h2o2_rhf_rijk_analytic_raman_532nm_631gd`. `water_rhf_raman_532nm_631gd`
sets `hessian numerical` and is the semi-numerical control.

**MPI:** H2O2 at 532 nm under 3 ranks equals serial to roundoff (activities
4.1e-13). Checked by hand, not a registered case.

**Static Raman, unchanged:** every existing pin passes on the new formula.
That covers H2O2, CH4 Td, CH3I with ECP, RI-JK H2O2, the semi-numerical
cases and the 13 polarizability cases.

**What the a↔b check means now.** `alpha_derivative_asymmetry` is ~0 by
construction, because Λ is symmetric in a and b. The V_vo derivation was not
manifestly symmetric, which made that check informative. Its role passes to
the ω = 0 comparison and the semi-numerical gates.

## Ruled out, with reasons

- **Extending the V_vo derivation to ω > 0.** It differentiates the static
  stationarity condition L U = −d. Several of its terms (F̄^a in R) are only
  right at the static solution, and substituting U(ω) for U leaves the
  ω W terms unaccounted for. The Lagrangian holds for any ω, and keeping
  both would be two mechanisms for the same quantity.
- **Solving the second-order responses.** That is 9U extra columns for each
  of (A + B) and (A − B); 2n+1 makes them unnecessary.

## Cost

Beyond static Raman, per frequency run:
- the dynamic solve, a 2 × 3-column GMRES with two batched passes per
  iteration;
- three more channels in the batched Fock pass and in the derivative pass.

Piece E (`FREQUENCY_CLOSURE_SCOPE.md`) would merge the two passes per
iteration into one.

## Not in this scope

- Resonance Raman (damped, complex-ω response).
- UHF, RKS and UKS: they follow their analytic Hessians (Open Work item 12).
- KS Raman would also need the third XC derivative.
