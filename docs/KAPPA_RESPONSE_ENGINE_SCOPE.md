# Should ccgen derive orbital response (κ) and emit it onto Planck's AO kernels?

Scope, opened 2026-11-29. Nothing is built. It expires when the work lands or
is declined; rewrite it then as the answer. Status lives in
`vault/Status/Open Work.md`.

## The question

ccgen derives correlated equations by BCH expansion, Wick contraction and
projection, and differentiates them (`lagrangian.differentiate`: Λ;
`density_terms`: ∂L/∂f, ∂L/∂v). What it cannot reach is the orbitals: every
f and v is a fixed MO tensor, so analytic derivatives stop at the
amplitudes. Geometry also enters through the AO integrals and through the
orbital rotation C^x = C U^x, and U^x comes from CPHF.

This scope asks whether the same algebra, applied to an orbital-rotation
operator κ, should generate the orbital-response layer as well: the HF
gradient and Hessian, the CPHF operator and right-hand sides, and the
orbital terms of correlated Lagrangians. The engine only counts if its
output runs on AO-direct kernels. Deriving formulas alone is not the goal;
the RHF ones are textbook.

## Answer in one paragraph

**Probably yes, but only as the second consumer of hand-written AO kernels,
and only once a correlated method needs orbital relaxation that is painful
to derive by hand.**

- **The algebra is nearly free.** ccgen already produces the CPHF operator
  unchanged (below).
- **The work is the lowering.** Generated MO-basis terms have to be mapped
  onto AO primitives: J/K, derivative J/K, and 1e and ERI derivative
  contractions.
- **Those primitives come first.** They are steps 1–3 and 7 of
  `docs/ANALYTIC_HESSIAN_SCOPE.md`, and the hand-written RHF Hessian needs
  them anyway.
- **The decider is a second method.** For RHF alone the engine costs more
  than the ~10 terms it replaces. It pays when it serves orbital-relaxed
  MP2 and CC.

## What already exists

### Algebra (ccgen)

Both projections below run unchanged (measured 2026-11-29 with
`_generate_manifold_equation`, the routine `methods/ccsd_t.py` uses for
bare operator products):

```
<Φ_i^a| H T1 |0>  =  f(a,b) t1(b,i) − f(j,i) t1(a,j) − t1(b,j) v(i,b,j,a)
<Φ_ij^ab| V_N |0> =  v(i,j,a,b)
```

They are the textbook A_ai,bj = f_ab δ_ij − f_ij δ_ab + ⟨aj||ib⟩ and
B = ⟨ij||ab⟩, so A + B, the CPHF operator, is already derivable.

| Piece | Where | State |
|---|---|---|
| BCH ladder to a chosen order | `algebra.bch_levels(H, T, max_order)` | exists |
| Generic ladder operators (a de-excitation is constructible) | `sqops.create` / `annihilate` | exists, untested for κ |
| Projection of bare products | `generate._generate_manifold_equation` | exists |
| Differentiation by tensor name | `lagrangian.differentiate` | exists |
| Densities ∂L/∂f, ∂L/∂v | `lagrangian.density_terms` | 1-RDM exists; 2-RDM scoped (`docs/CC_TWO_RDM_SCOPE.md`) |
| Normal-ordered H only (F_N + V_N); E_HF is the dropped constant | `hamiltonian.py` | gap: K1 |
| Geometry-derivative tensors and the orthonormality connection | — | gap: K2 |

### AO kernels (Planck)

| Kernel | Where | State |
|---|---|---|
| Orbital Hessian action (A + B), RHF and UHF | `Correlation::OrbitalHessian` (`src/post_hf/orbital_hessian.h`) | exists |
| CPHF solves | `solve_rhf_cphf`, `solve_uhf_cphf` | exists |
| Direct J and K | `_compute_2e_j_direct`, `_compute_2e_k_direct` (`src/integrals/base.h`) | exists |
| First-derivative ERI contraction | `Gradient::compute_eri_deriv_dispatch` | exists, gradient-shaped (contracted to 3N) |
| S^x, h^x as 3N AO matrices | — | `ANALYTIC_HESSIAN_SCOPE` step 5 |
| ERI second derivatives contracted with P⊗P | — | step 2 |
| Derivative Fock matrices G^x[P] | — | step 3 |
| Multi-density Fock build | — | step 7 |

### Oracles

Every engine output has an independent reference that already exists or
will exist first:

- PySCF `hessian.RHF` for the RHF Hessian;
- Planck's hand-written RMP2 and UMP2 analytic gradients for the
  orbital-relaxed MP2 Lagrangian;
- the hand-written analytic RHF Hessian, once the Hessian scope lands.

## The formalism

Parametrize the orbitals by an anti-Hermitian
κ = Σ_ai κ_ai (a†_a a_i − a†_i a_a) and expand
E(κ) = ⟨0| e^{−κ} H e^{κ} |0⟩ with BCH:

| Order in κ | Term |
|---|---|
| 0 | E_HF |
| 1 | the orbital gradient ⟨0\|[H, κ]\|0⟩; zero at convergence (Brillouin) |
| 2 | the orbital Hessian, A ± B |

Geometry enters as H(x) with derivative integrals. Orthonormality fixes the
occupied–occupied block of the response, U^x_ij + U^x_ji = −S^x_ij, and the
symmetric connection gives the usual h̃^x = h^x − ½{S^x, h}. A correlated
method adds its amplitude Lagrangian and a multiplier z for the orbital
gradient. The z equations are the Z-vector, and ∂L/∂κ gives their
right-hand side.

## Steps

Each step has its own gate. Step K3 is the decision point.

- **K0. Oracle for what exists.**
  - Lower the A and B expressions above to numpy over FCIDUMP integrals
    (`fcidump <path>`).
  - Check them against `OrbitalHessian` applied to random vectors on
    water/STO-3G and a C1 molecule. Gate ≤ 1e-12.
  - This is useful on its own: an algebraic check of the hand-written CPHF
    operator beside the PySCF one.
- **K1. κ and the reference energy.**
  - Add a κ operator with de-excitations, and the scalar reference terms
    Σ h_ii + ½ Σ ⟨ij||ij⟩ (a non-normal-ordered H, or E0 as an explicit
    term).
  - Expand to second order and recover E_HF, the Brillouin gradient and
    A ± B.
  - Gate: term for term against K0, and against `<Φ_i^a|H|0>` for the
    gradient.
- **K2. Geometry derivatives.**
  - Add derivative tensors (h^x, S^x, v^x, and second derivatives) and the
    connection rule, then generate E^x and E^{xy} for RHF.
  - Gate: symbolically equal to the Pople (1979) Hessian as implemented in
    PySCF `hessian/rhf.py`, term for term. Numbers are K3's gate.
- **K3. Lowering onto AO kernels: the decision point.**
  - Recognize generated MO-basis terms and emit calls to AO primitives
    instead of MO tensor contractions. For example, tr(P G^x[P]) becomes a
    derivative J/K contraction, and Σ U^x (A+B) U^y becomes CPHF plus the
    orbital Hessian action.
  - Requires `ANALYTIC_HESSIAN_SCOPE` steps 1 and 5–7 to exist.
  - Gate: the generated RHF Hessian equals the hand-written one to 1e-10
    and PySCF `hessian.RHF` to the printed digits, at the same cost (no MO
    transform of derivative ERIs).
  - If the lowering needs a hand-written rule for every term, stop: the
    engine is then a slower way of writing the hand-written code.
- **K4. The first consumer that pays: orbital-relaxed MP2.**
  - Lagrangian L = E_MP2 + Σ λ R + Σ z_ai g_ai(κ). The engine generates the
    Z-vector right-hand side and the relaxed densities.
  - Gate: the analytic RMP2 and UMP2 gradients equal the existing
    hand-written ones (`src/post_hf/mp2_gradient.cpp`) to 1e-10.
  - The algebra is small, but this is the cleanest end-to-end test of the
    lowering against a trusted implementation.
- **K5. The payoff: orbital-relaxed CC gradients at any rank.**
  - Generated Λ, the 2-RDM (`docs/CC_TWO_RDM_SCOPE.md`) and the orbital
    Z-vector, with no hand derivation per rank.
  - Gate: PySCF CCSD gradients, and energy finite differences beyond CCSD
    (PySCF has no CCSDT gradient).
  - Hessians for correlated methods follow from the same Lagrangian at
    second order (amplitude response t^x by differentiating the residual).
    They are a later scope.

## Ruled out or deferred, with reasons

- **Emitting derivative terms in the MO basis.** It needs 3N MO transforms
  of derivative ERIs: about 3N × N⁵ work and n⁴ memory per perturbation,
  against 3N × N⁴ screened for AO-direct G^x[P]. Correct but unusable past
  small molecules. K3 exists to avoid it.
- **KS.** f_xc, g_xc and grid-weight derivatives are quadrature, not Wick
  algebra. KS response stays hand-written
  (`build_spin_conserving_ks_hessian`, `docs/DFT_ANALYTIC_FXC_HESSIAN.md`).
  A KS Lagrangian could still borrow the generated Coulomb and exchange
  terms.
- **CASSCF.** Wick's theorem against a single-determinant Fermi vacuum does
  not apply to a multiconfigurational reference. That needs generalized
  normal ordering with RDM cumulants, a different engine. The CASSCF
  Hessian action stays as it is (`delta_g_sa_action`, a central difference
  of the analytic orbital gradient).
- **Automatic differentiation through the integral code** (the route
  PySCF's pyscfad takes in JAX). In C++ it means differentiating the OS,
  HGP and Rys engines and the SCF loop. It is heavy, and it does not give
  the AO-direct cost structure without the same hand-written kernels.
- **Deriving the RHF Hessian with the engine before the hand-written one
  exists.** The hand-written Hessian is K3's oracle and the source of its
  kernels; building the engine first leaves it without either.

## Not in this scope

- ROHF κ (three orbital blocks; possible after K2).
- Electric-field response through the same engine (the polarizability
  already exists hand-written, `docs/IR_RAMAN_SPECTRA.md`).
- Correlated Hessians, beyond noting that they follow from K5's Lagrangian.
