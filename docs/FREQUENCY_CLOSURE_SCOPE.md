# What is left before "cheaper frequencies" (Open Work item 7) can close?

Scope, open. Status lives in `vault/Status/`. It builds on
`docs/FREQUENCY_COST.md` (the semi-numerical Hessian made cheap),
`docs/ANALYTIC_HESSIAN.md` (the analytic RHF Hessian, now the default) and
`docs/ANALYTIC_PROPERTY_DERIVATIVES.md` (analytic IR and static Raman).

## Answer so far

**Two code pieces and one measurement close item 7. The UHF and KS
Hessians are a separate item.**

Item 7 closes when every frequency-type run the HF binary can do takes the
analytic Hessian, or, where it cannot, takes a semi-numerical Hessian whose
cost has been measured:

| Piece | Size | Blocked by |
|---|---|---|
| A. Imaginary-mode following through `hessian auto` | small | done 2026-12-02 |
| B. The RI-JK analytic Hessian, with IR and Raman | large | done 2026-12-02 |
| C. Analytic Raman at a laser wavelength (dynamic α) | medium | nothing |
| D. The scaling measurements: multi-node MPI, a 30–40-atom molecule, the analytic path's memory | measurement | cluster time |
| E. One pass for (A + B) and (A − B) in the dynamic response | small, optional | nothing |

**The UHF and KS analytic Hessians are not part of item 7.** They moved to
Open Work item 12 (decided 2026-12-02). Each is a Hessian of its own size:
UHF needs the spin-resolved CPHF, the UHF derivative Fock and the assembly.
KS also needs the XC second derivatives, f_xc in the response and the
grid-weight derivatives. Until then their frequency runs take the
semi-numerical Hessian, whose cost D measures.

## A. Imaginary-mode following through `hessian auto` (done 2026-12-02)

Imaginary-mode following used to call `Freq::compute_hessian` directly, so
it always took the semi-numerical Hessian. Both it and the frequency block
now call `Freq::compute_selected_hessian` (`src/freq/analytic_hessian.cpp`),
the one place the `hessian` keyword and `analytic_hessian_refusal` decide.

**Gate:** linear H2O / STO-3G, run under `hessian auto`
(`linear_water_imagfollow_analytic_sto3g`, core) and under `hessian
numerical` (`linear_water_imagfollow_numerical_sto3g`). Both follow the same
mode (2254.93i against 2254.90i cm⁻¹) and reach −74.9659012142 Eh to every
printed digit.

## B. The RI-JK analytic Hessian (done 2026-12-02)

Answer: `docs/RI_JK_HESSIAN.md`. RHF frequency runs under `scf_ri_jk` take
the analytic Hessian, with IR and static Raman, under `hessian auto`.

- **What changed.** The explicit ERI Hessian and the derivative Fock got
  fitted twins (`build_ri_scf_two_electron_hessian`,
  `build_ri_derivative_fock`), picked on `scf_ri_jk`. The CPHF, assembly,
  IR and Raman carry over unchanged.
- **Accuracy.** Every element equals PySCF `df.hessian.rhf` on water
  (2.4e-10) and C1 H2O2 (3.2e-9, PySCF's own translational-invariance
  error), spherical 6-31G* / def2-universal-JKFIT.
- **Other gates:** symmetry on against off; MPI at 2 and 3 ranks;
  IR and Raman against the semi-numerical run.

## C. Analytic Raman at a laser wavelength

Scoped in `docs/ANALYTIC_DYNAMIC_RAMAN_SCOPE.md`: the derivative of the
response Lagrangian of α(ω) in AO-invariant form, one formula for ω ≥ 0,
replacing the static V_vo derivation. The sketch below is the original
outline; the scope supersedes it where they differ.

With `laser_wavelength` the Raman activities use α(ω₀). The dynamic
response is the pair z = (u, v):

    (A + B) u − ω v = d,   (A − B) v − ω u = 0,

as `frequency_response_solver` solves it. u gives the symmetric response
density, and α_ab(ω) = −tr(P^a(ω) d^b). The 2n+1 rule still holds in the
quasienergy formulation, so ∂α_ab(ω)/∂x again needs only first-order
quantities: U^x, and u^a, v^a for the three fields.

**What changes from the static derivation:**

- **The v^a residual.** The second-order equation gains a residual R_v
  alongside R_u, contracted with v^b. It holds the (A − B)^x terms: orbital
  rotation of the antisymmetric response densities by U^x, and the
  exchange-only derivative K^x on those densities.
- **An exchange-only derivative channel** in `_compute_derivative_fock`
  for antisymmetric densities (Pj = null, a non-symmetric Pk). The batched
  Fock pass already gates raw K of an antisymmetric density; the derivative
  accumulator needs its own gate (each channel against FD of K at fixed
  density). Under RI-JK, `build_ri_derivative_fock` needs the same channel:
  its K^x formula holds for any D, but the M + Mᵀ assembly assumes D = Dᵀ,
  so today it refuses a non-symmetric density.
- **An antisymmetric known density** in the batched Fock pass, as
  `OrbitalHessian::minus` already uses.

**Gates:**

- **ω → 0:** the result equals the static ∂α to roundoff. This is exact
  and checks continuity of every new term.
- **Symmetry:** ∂α_ab(ω) = ∂α_ba(ω), as for the static case.
- **Against the semi-numerical run:** activities and Stokes cross-sections
  equal the semi-numerical run of `water_rhf_raman_532nm_631gd` within its
  step error, plus a C1 case.

Lifting the refusal then makes `hessian auto` take the analytic path for
laser Raman too.

## D. The scaling measurements

These need hardware, not code (`tests/benchmarks/CLUSTER_RUNBOOK.md`):

- **Semi-numerical MPI speedup** at 1/2/4/8/16 ranks on one and two nodes
  (`FREQUENCY_COST.md`, Not done). It still serves every fallback run (UHF,
  KS, PCM, correlated).
- **Analytic MPI scaling** on the same ranks. Only the integral passes
  split; the 1e terms, the ECP terms and the dense algebra are replicated,
  so they set its ceiling.
- **A 30–40-atom C1 molecule**, both methods, one node: confirms the trend
  behind the default (6.7× on 18 atoms).
- **The analytic path's memory.** It holds 3N matrices each of S^x, F^x and
  the derivative integrals, plus, with Raman, 3 × 3U known densities and
  9N dipole-derivative matrices: O(N · nb²). If the 30–40-atom run shows it
  binding, process the response columns in blocks. That costs one more
  integral pass per block, and the CPHF already solves in blocks.

## E. One pass for (A + B) and (A − B) (optional)

The dynamic response applies (A + B) and (A − B) as two batched Fock
passes per iteration (`frequency_response_solver`, a `ponytail:` note).
One pass carrying both channel sets halves the integral passes of every
dynamic-α solve: piece C's field responses, and the semi-numerical laser
Raman at every displacement. Gate: bitwise or roundoff-equal α(ω) on the
existing `pyscf-properties` cases.

## Order

A and B are done. C is next, and E with it, since C is its main
beneficiary. D runs whenever cluster time exists,
alongside the code.

## Not in this scope

- The UHF and RKS/UKS analytic Hessians: Open Work item 12.
- Analytic MP2 and CC Hessians. They need second-order response, and the
  semi-numerical route stays theirs (`ANALYTIC_HESSIAN.md`, ruled out).
- A PCM Hessian (the cavity's second derivatives).
- Imaginary-mode following in `planck-dft` and under PCM (Open Work, nice
  to have).
