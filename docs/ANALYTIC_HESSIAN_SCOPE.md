# What does an analytic RHF Hessian need in Planck, and when does it beat the semi-numerical one?

Scope, opened 2026-11-29. It expires when the work lands; rewrite it then
as the answer. Status lives in `vault/Status/`. It builds on
`docs/FREQUENCY_COST.md`, which made the semi-numerical Hessian as cheap as
it gets without second derivatives.

**Order changed 2026-12-01: step 7 first.** The multi-density Fock build
decides whether this scope pays, and it has users before any Hessian
integral exists. The polarizability and Raman solves run three field
directions per solve (`docs/IR_RAMAN_SPECTRA.md`, Cost: Raman is 3.7× a
frequency run for RHF and 15× for RKS B3LYP). So step 7 is built first and
measured on those solves, then steps 1–5 follow.

Progress on step 7:

| Part | State |
|---|---|
| Batched integral pass (`_compute_2e_fock_batch`) | done 2026-12-01 |
| Batched orbital-Hessian actions and block CPHF | next |
| Polarizability/Raman on the block solve, re-timed | after that |
| KS: batched f_xc kernel action for CPKS | after the HF measurement |

## Why, and the bar it has to clear

The semi-numerical Hessian costs 6U gradients (U symmetry-unique atoms),
each a warm-started SCF of about 14 Fock builds plus one gradient pass:
about **84U Fock builds + 6U gradient passes**, split across MPI ranks. An
analytic RHF Hessian replaces that with:

- one pass of second-derivative integrals contracted with P⊗P,
- one pass of first-derivative integrals scattered into 3N derivative Fock
  matrices, and
- 3U coupled-perturbed HF solves, each about 10–15 orbital-Hessian actions.

Done naively, one Fock build per action and per coordinate, the CPHF part
is 30–45U Fock builds. Add the integral passes and that is at best a 2×
win, which MPI across displacements already matches on a few nodes. **The
analytic route pays only if all 3U right-hand sides share one pass over the
integrals per CPHF iteration (a multi-density Fock build).** Then an
iteration costs about one Fock build, the whole Hessian costs roughly
15 Fock builds + a few gradient passes regardless of N, and the gap grows
linearly with system size. The scope is ordered around that.

It also removes the step-size noise floor: grid-orientation and SCF
convergence noise in finite differences of gradients (`docs/DFT_DEFAULT_GRID_SCOPE.md`
S4 measured it for DFT).

## The formula, and the reference implementation to follow

RHF (Pople, Krishnan, Schlegel, Binkley 1979; PySCF `hessian/rhf.py`):

The Hessian is two parts:

- **Explicit** (orbitals held fixed): Σ P h^{xy} + ½ Σ P P (μν||λσ)^{xy}
  − Σ W S^{xy} + V_nn^{xy}. This is the gradient differentiated once more
  with P and W frozen.
- **Response**: the orbital response U^x to each coordinate x, from the
  CPHF equations A U^x = −(F^x − ε S^x)_vo. Its occupied–occupied block is
  fixed by orthonormality, U^x_ij = −½ S^x_ij. The response contracted with
  the derivative Fock F^y and S^y gives the second part.

Take the exact assembly, signs and occupied–occupied terms term by term from
PySCF's `partial_hess_elec`, `make_h1`, `solve_mo1` and `hess_elec`. PySCF
2.15.0 is in `tests/pyscf/.venv` with `hessian.RHF`.

## What exists, and what does not

| Piece | Exists | Missing |
|---|---|---|
| 1e first derivatives | `_compute_1e_deriv_A` (S, T), `_compute_nuclear_deriv_{A,C}` (V) per shell pair, contracted into the gradient | as 3N AO matrices S^x, h^x |
| 1e second derivatives | — | S^{xy}, T^{xy}, V^{xy} contracted with P and W |
| ERI first derivatives | `_compute_eri_deriv_elem` (OS, HGP via `compute_eri_deriv_dispatch`), contracted with P⊗P in the gradient | scattered into 3N derivative Fock matrices G^x[P] |
| ERI second derivatives | the AM-shift construction (`wceri_A/B/C` weighting a generic `_os_eri_primitive` at shifted angular momentum) | the doubly shifted, doubly weighted version |
| CPHF | `solve_rhf_cphf` (GMRES, one RHS), matrix-free `OrbitalHessian` (one Fock build per action) | 3N right-hand sides; a multi-density Fock build |
| Symmetry and MPI over coordinates | `cartesian_symmetry_operations`, the D_R column fill, `Mpi::Stripe` / `ScopedLocal` in `compute_hessian` | reuse for the response columns |
| Oracle | the semi-numerical Hessian, bitwise-stable across ranks | — |

Second derivatives of the nuclear-attraction operator centre follow from
translational invariance per nucleus (∂_C = −(∂_A + ∂_B) on the
one-nucleus integral), so every V^{xy} term comes from A/B shifts. No
C-centre second-derivative kernel is needed.

## Steps

Each step has its own oracle before anything is assembled. Cartesian RHF,
no ECP, no PCM, no RI until step 8.

1. **1e derivative matrices.** S^x and h^x as 3N AO matrices, plus the 1e
   explicit Hessian Σ P h^{xy} − Σ W S^{xy}. Oracle: central differences of
   the 1e matrices and of the 1e gradient terms at fixed P and W
   (`planck-hessian-1e`, C1 H2O2 so no component is zero by symmetry).
2. **ERI second derivatives contracted with P⊗P** (Coulomb and exchange
   patterns), OS first, by the same AM-shift construction as the gradient.
   Correctness first; the gradient's own history
   (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`) is the template for the later
   block kernel. Oracle: FD of the gradient's 2e term at fixed AO density.
3. **Derivative Fock matrices** G^x[P] in one pass over derivative quartets
   (3N·nb² memory). Oracle: FD of `two_electron_fock(P)` at fixed P with
   the basis moved.
4. **3N CPHF solves.** The right-hand side (F^x − ε S^x)_ai with the
   occupied–occupied S^x terms. First as 3N calls of `solve_rhf_cphf`.
   Oracle: the assembled Hessian (step 5); there is no cheaper one for U^x.
5. **Assembly and driver.** `hessian analytic` in `%begin_geom` (default
   stays semi-numerical until step 7 measures a win). It returns into the
   same `HessianResult` / `vibrational_analysis`. Gates: PySCF
   `hessian.RHF` on water and C1 H2O2, every Hessian element to ~1e-7
   Ha/Bohr²; Planck's semi-numerical Hessian on every RHF frequency case to
   ~1e-5 (its step-size error).
6. **Reuse the cheap levers.** Response columns only for symmetry-unique
   atoms (the explicit part is cheap and computed whole; image columns
   come from D_R exactly as now). CPHF solves striped over ranks with
   `Mpi::Stripe` + `ScopedLocal`, as the displacements are today. Gate:
   symmetry on vs off, MPI vs serial, bitwise.
7. **Multi-density Fock build**, the step that decides the scope. A fused
   quartet loop that contracts k densities per integral (J and K), used by
   a block CPHF (all 3U right-hand sides per iteration). Gate: equals k
   single-density builds to roundoff. Then measure analytic against
   semi-numerical on C1 cyclohexane/6-31G (the `FREQUENCY_COST.md`
   fixture) and on a 30–40-atom molecule. Flip the default only if it wins
   single-node and at equal ranks. The same build would serve the
   TDDFT/stability matrix-free operators.

   **Built: the batched integral pass.** A batch is a list of channels
   `FockChannel {Pj, cj, Pk, ck}` (`src/integrals/fock_accumulate.h`), each
   giving one output `cj·J[Pj] + ck·K[Pk]`. It is one more terminal
   accumulate mode of the shared fused loop (`fused_fock_build`, `dens.channels`),
   so every engine, screening rule, symmetry mode, the dense digestion and
   the MPI reduce come with it. Every existing mode is a fixed channel set
   (RHF `{P, 1, P, −½}`, UHF `{Pt, 1, Pσ, −1}`, raw J, raw K), and the
   single-density paths are unchanged.
   - Entries: `_compute_2e_fock_batch` (`src/integrals/base.h`) over
     `_compute_2e_fock_batch{,_auto}_direct` in OS, HGP and Rys.
   - Gate (`planck-fock-accumulate`, `check_batch_builders`): each channel
     equals its single-density build (RHF combined, raw J, both UHF spins,
     and raw K of an antisymmetric density), on OS, HGP, Rys and Auto,
     water STO-3G and 6-31G\*, with and without integral-symmetry ops. Most
     channels are bitwise equal; the rest agree to ≤ 3.3e-15.
   - One batched pass with one channel performs the same floating-point
     operations as today's combined RHF and UHF builds (the same `(c·P)·v`
     products, dense weights ½·c_j and ¼·c_k, and bin count below
     nb ≈ 720). So routing the orbital Hessian's single actions through it
     should leave the MP2 Z-vector and SOSCF bitwise unchanged; to be
     checked when that lands.

   **Found on the way: GMRES spends two actions per iteration.**
   `DFT::Response::gmres` (`src/dft/response_gmres.h`) applies the operator
   to each new Krylov direction and then again to the updated iterate, to
   check the true residual. Since A is linear, A·x = A·x_start +
   (A·directions)·y from products it already has, so the second action is
   needed only to confirm convergence at the end. Every CPHF, CPKS and
   polarizability solve currently pays about 2× the actions it needs. The
   block CPHF solver computes the residual from stored products and
   confirms once. The double-hybrid Z-vector keeps the fresh-action check
   on purpose, and it is untouched.
8. **Spherical, ECP and RI.** Spherical by the existing lift
   (`to_cartesian` at the integral skin, as the gradients do); ECP through
   libecpint's second derivatives (`ECPIntegrator::compute_hessian`
   contracts with a density; the U^x matrices need its derivative
   integrals). RI-JK needs 3c/2c second derivatives. Each is refused by
   name until it lands.

## Ruled out or deferred, with reasons

- **Analytic Hessians for MP2 and CC.** They need second-order response
  (Z-vector on top of U^x). The semi-numerical route stays their path.
- **A naive 3N-sequential CPHF as the end state.** At about 2× it does not
  beat MPI across displacements; step 7 is not optional.
- **Storing ERI second derivatives.** They are contracted on the fly; the
  9N² result is the only output.
- **Starting from DFT**, although it is what users run. It adds the XC
  second derivatives, f_xc in the response (the KS stability analytic f_xc
  product exists, `docs/KS_STABILITY.md`) and grid-weight derivatives. Do
  it after RHF proves the multi-density path.

## Not in this scope

- UHF (the UHF `OrbitalHessian` exists; it is the next scope after RHF),
  RKS/UKS, PCM, ROHF.
- IR and Raman intensities: semi-numerical on the displacement loop first
  (`docs/IR_RAMAN_SPECTRA.md`); analytic dipole and polarizability derivatives
  come almost free once U^x exists, as a follow-up.
