# Block response, then an analytic RHF Hessian: what does each need, and when does the Hessian beat the semi-numerical one?

Scope, opened 2026-11-29, rescoped 2026-12-01. It expires when the work
lands; rewrite it then as the answer. Status lives in `vault/Status/`. It
builds on `docs/FREQUENCY_COST.md`, which made the semi-numerical Hessian as
cheap as it gets without second derivatives.

## Where it stands (2026-12-01)

**Part A, the block response solve, is done.** Response solves now share
one integral pass (and, for KS, one grid pass) per iteration for all their
right-hand sides. The GMRES under them applies the operator once per
iteration instead of twice. Measured on Raman, water 6-31G\*, 18
displacements:

| Case | Raman before | Raman now | Ratio to a frequency run |
|---|---|---|---|
| RHF | 1.16 s | 0.56 s | 3.7× → 1.7× |
| RKS B3LYP, unpruned 150 × 590 | 89.1 s | 18.8 s | 15× → 2.8× |
| One CPKS α (RKS B3LYP) | 4.45 s | 1.25 s | |

That was the condition for part B: the shared pass delivers the speedup the
Hessian's CPHF depends on.

**Part B, the analytic RHF Hessian, has its explicit terms.** S^x, h^x,
the explicit 1e Hessian Σ P h^{xy} − Σ W S^{xy} and the explicit ERI
Hessian ¼ Σ Γ ∂²(pq|rs) equal five-point finite differences on C1 H2O2 /
6-31G\* to ≤ 1.3e-11 relative (`planck-hessian-terms`).

**Next: step 7**, the derivative Fock matrices G^x[P].

| Step | What | State |
|---|---|---|
| **A. Block response** | | |
| 1 | Batched integral pass | done (`1b6c3487`) |
| 2 | Batched orbital-Hessian actions and block GMRES | done (`820ac225`) |
| 3 | Polarizability and Raman on the block solve | done (`820ac225`): RHF Raman 3.7× → 1.7× |
| 4 | KS: batched J/K and f_xc actions | done (`4c67f790`): RKS Raman 8.2× → 2.8× |
| **B. Analytic RHF Hessian** | | |
| 5 | 1e derivative matrices and the 1e Hessian | done (`01714763`) |
| 6 | ERI second derivatives contracted with P⊗P | done |
| 7 | Derivative Fock matrices G^x[P] | next |
| 8 | 3N CPHF on the block solve | not started |
| 9 | Assembly, driver, and the measurement that decides the default | not started |
| 10 | Symmetry-unique columns and MPI | not started |
| 11 | Spherical, ECP and RI | not started |

## Why this order, and the bar the Hessian has to clear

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
integrals per CPHF iteration.** Then an iteration costs about one Fock
build, the whole Hessian costs roughly 15 Fock builds + a few gradient
passes regardless of N, and the gap grows linearly with system size.

That shared pass needs no Hessian integral, and it had users already:
polarizability and Raman solved three field directions one after another,
at every displaced geometry. So part A built it and measured it there
first, and part B started only once it delivered.

The analytic Hessian also removes the step-size noise floor: grid-orientation
and SCF convergence noise in finite differences of gradients
(`docs/DFT_DEFAULT_GRID_SCOPE.md` S4 measured it for DFT).

## Part A: block response (done)

### 1. Batched integral pass

A batch is a list of channels `FockChannel {Pj, cj, Pk, ck}`
(`src/integrals/fock_accumulate.h`), each giving one output
`cj·J[Pj] + ck·K[Pk]`. It is one more terminal-accumulate mode of the
shared fused loop (`fused_fock_build`, `dens.channels`), so every engine,
screening rule, symmetry mode, the dense digestion and the MPI reduce come
with it. Every existing mode is a fixed channel set (RHF `{P, 1, P, −½}`,
UHF `{Pt, 1, Pσ, −1}`, raw J, raw K), and the single-density paths are
unchanged.

- Entries: `_compute_2e_fock_batch` (`src/integrals/base.h`) over
  `_compute_2e_fock_batch{,_auto}_direct` in OS, HGP and Rys.
- Gate (`planck-fock-accumulate`, `check_batch_builders`): each channel
  equals its single-density build (RHF combined, raw J, both UHF spins, and
  raw K of an antisymmetric density), on OS, HGP, Rys and Auto, water
  STO-3G and 6-31G\*, with and without integral-symmetry ops. Most channels
  are bitwise equal; the rest agree to ≤ 3.3e-15.
- One batched pass with one channel performs the same floating-point
  operations as the combined RHF and UHF builds: the same `(c·P)·v`
  products, dense weights ½·c_j and ¼·c_k, and the same bin count below
  nb ≈ 720.

### 2. Batched orbital-Hessian actions and block GMRES

- `SCF::fock_batch` (`src/scf/scf.cpp`): channels in the working basis,
  each distinct density lifted to Cartesian once, outputs lowered back.
  Under RI-JK each channel is built from the fitted J and K, with no shared
  pass (the fitted build is already cheap).
- `OrbitalHessian::apply(X)` and `minus(X)`: (A + B) and (A − B) on every
  column of X in one `fock_batch`. The single-vector actions are their
  one-column case, so the MP2 Z-vector and SOSCF go through the same code.
- `DFT::Response::gmres_batch` (`src/dft/response_gmres.h`): k restarted,
  right-preconditioned GMRES solves in lockstep, one batched action per
  iteration for all active columns.

**GMRES spent two actions per iteration.** `DFT::Response::gmres` applies
the operator to each new Krylov direction and then again to the updated
iterate, to check the true residual. A is linear, so
A·x = A·x_start + (A·directions)·y from products it already has. The block
solver computes the residual that way and spends a fresh action only to
confirm a column that passes. If the confirmed residual fails (drift), the
column restarts from it. Every CPHF, CPKS and polarizability solve paid
about 2× the actions it needed. The double-hybrid Z-vector keeps `gmres`
and its fresh-action check on purpose, and it is untouched.

Gates: the MP2 gradient and SOSCF regression cases, which now run the
single-vector actions through the batch, and every static and dynamic
polarizability case (pinned to 1e-7) all pass. Bitwise equality of the
non-RI cases, expected from the argument in step 1, was not checked
separately; RI cases may move at roundoff, since `build_ri_j − ½ build_ri_k`
replaces `build_ri_fock_rhf`.

### 3. Polarizability and Raman on the block solve

`polarizability_from_response` hands all three field directions to one
solver call (`SpinResponseSolver` takes k right-hand sides).
`static_response_solver` and `frequency_response_solver` both run
`gmres_batch`. HF passes the batched `OrbitalHessian`.

With steps 1–3, RHF Raman went from 1.16 s to 0.56 s (3.7× → 1.7× a
frequency run), inside the 1.5–2× the shared pass predicted. KS gained only
from the halved action count at this point (89.1 → 51.8 s), since its
operator was not batched yet.

Gates: all 74 spectroscopy, polarizability, MP2-gradient, MP2
geometry/frequency and SOSCF cases pass. One of them,
`h2o2_rks_b2plyp_polarizability_rejected`, failed first on a stale expected
message (the Raman commit had reworded the refusal) and was updated.

Left for later: the dynamic solve applies (A + B) and (A − B) as two
batched passes per iteration; one pass could carry both channel sets.

### 4. KS: batched J/K and f_xc actions

**Measured first.** With temporary timers in the KS (A + B) action
(`build_uks_orbital_hessian_op`), one RKS B3LYP α on the 150 × 590 grid
spent, over 28 actions:

| Part | Time |
|---|---|
| f_xc kernel on the grid (`UKSXCKernel::apply`) | 2.08 s (74 ms per action) |
| J | 0.018 s |
| K | 0.023 s |

The kernel's loop over 128-point blocks was serial, and it re-read the AO
values for every vector.

**Built:**

- `UKSXCKernel::apply_batch` (`src/dft/analytic_hessian.cpp`): k trial
  pairs per grid pass. Each block's contribution for every trial comes from
  one product, φᵀ[½ φ∘c + p]; the output is Z + Zᵀ. Blocks go round-robin
  into fixed bins, each bin in increasing block order, bins summed in bin
  order, so the result does not depend on the thread count (the fused Fock
  build's rule). `apply` is the one-trial case.
- `build_uks_orbital_hessian_batch_op` and
  `build_uks_orbital_hessian_minus_batch_op`
  (`src/dft/ks_orbital_hessian.cpp`): (A + B) and (A − B) on every column.
  The kernel goes through `apply_batch`. J and the full-range K of every
  column and spin come from one Coulomb pass with channels
  `{dPt, 1, dPσ, −c_fr}`, and short-range K from one more; before, J and K
  were separate passes per vector. The single-vector builders (SOSCF,
  stability) wrap them.
- `build_spin_conserving_ks_hessian` prepares the kernel once for both
  forms, and the KS polarizability passes the batched operator.

**Result:** one CPKS α 4.45 → 1.25 s; RKS B3LYP Raman 51.8 → 18.8 s.

**Gates:** all 65 KS cases touching the response operator or the kernel
pass: polarizability (static, dynamic, RI-JK, spherical), Raman, TDDFT,
KS stability and KS SOSCF. The summation order changed, so these move at
roundoff, within every pin.

**Behavior change:** a failed kernel action now returns NaN, which the
solvers report, instead of the silent zero vector the single-vector op
returned.

## Part B: analytic RHF Hessian

### The formula, and the reference implementation to follow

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

### What exists, and what does not

| Piece | Exists | Missing |
|---|---|---|
| 1e first derivatives | S^x, h^x as 3N AO matrices (`_compute_1e_first_derivatives`, step 5) | — |
| 1e second derivatives | the explicit 1e Hessian (`_compute_1e_hessian`, step 5) | the ECP term (step 11) |
| ERI first derivatives | `_compute_eri_deriv_elem` (OS, HGP via `compute_eri_deriv_dispatch`), contracted with P⊗P in the gradient | scattered into 3N derivative Fock matrices G^x[P] |
| ERI second derivatives | the explicit ERI Hessian (`_compute_eri_hessian`, step 6), OS only | a block kernel (it is correctness-first) |
| CPHF | the block solve of part A (`OrbitalHessian::apply`, `gmres_batch`) | 3N right-hand sides from F^x and S^x |
| Symmetry and MPI over coordinates | `cartesian_symmetry_operations`, the D_R column fill, `Mpi::Stripe` / `ScopedLocal` in `compute_hessian` | reuse for the response columns |
| Oracle | the semi-numerical Hessian, bitwise-stable across ranks | — |

### Steps

Each step has its own oracle before anything is assembled. Cartesian RHF,
no ECP, no PCM, no RI until step 11.

5. **1e derivative matrices and the 1e Hessian (done).** In
   `src/integrals/os.cpp`, next to the first-derivative kernels:
   - `_compute_1e_deriv2_AA`: d²S and d²T with both derivatives on the bra
     centre. S and T depend on A − B only, so AB = −AA and BB = AA, and
     this one block is all they need.
   - `_compute_nuclear_deriv2`: the nuclear attraction of one nucleus,
     blocks AA, AB and BB. The operator-centre blocks follow from
     ∂_C = −(∂_A + ∂_B): CC = AA + AB + ABᵀ + BB, AC = −(AA + AB),
     BC = −(ABᵀ + BB). No C-centre second-derivative kernel.
   - Both apply the AM shift rule D_q φ_a = 2ζ φ_{a+q} − a_q φ_{a−q} twice to
     the existing primitive kernels (`_st_raw`, `_os_nuclear_primitive`).
   - `_compute_1e_first_derivatives`: S^x and h^x = T^x + V^x for every
     coordinate, assembled from the existing first-derivative kernels.
   - `_compute_1e_hessian`: Σ P h^{xy} − Σ W S^{xy} (3N × 3N), threaded over
     fixed bins summed in order.

   Gate (`planck-hessian-terms`, C1 H2O2 / Cartesian 6-31G\*, d shells so the
   shifts reach L = 4, five-point FD at h = 1e-3 Bohr; C1 so no component
   is zero by symmetry):

   | Check | max \|FD − analytic\|, relative |
   |---|---|
   | S^x vs FD of S | 1.1e-12 |
   | h^x vs FD of T + V | 1.3e-11 |
   | 1e Hessian vs FD of the 1e gradient at fixed P, W | 2.3e-12 |
   | Hessian symmetry | 7e-17 |
   | Translational invariance (rows sum to 0 over atoms) | 8e-16 |

   Mutation check: dropping the cross terms from CC fails the FD check at
   relative error 31 and breaks translational invariance. The gate links
   the Boys library (`require_boys_library`), as every integral test that
   reaches the nuclear-attraction kernel must. No ECP term yet (step 11);
   the nuclear repulsion Hessian joins at assembly (step 9).
6. **ERI second derivatives contracted with P⊗P (done).** In
   `src/integrals/os.cpp`:
   - `_compute_eri_deriv2_elem`: the 9 × 9 second derivatives of one
     Coulomb quartet with respect to centres A, B and C. Same-centre blocks
     apply the AM shift twice to one centre, cross-centre blocks once to
     each, each shift weighted by its own centre's exponent (α, β, γ). The
     ERI depends on relative positions only, so ∂_D = −(∂_A + ∂_B + ∂_C),
     and the 12 × 12 quartet block is (T ⊗ I) M (T ⊗ I)ᵀ with T mapping
     D to −(A + B + C).
   - `_compute_eri_hessian`: ¼ Σ Γ ∂²(pq|rs) over ordered quartets,
     Γ = 2 P_pq P_rs − c_x P_pr P_qs (RHF is c_x = 1). Same quartet walk,
     Γ permutation sum and ¼ as the gradient's 2e term
     (`two_electron_gradient.h`), Schwarz-screened, threaded over fixed
     bins.

   Correctness first: up to four primitive ERIs per derivative entry, with
   no reuse of repeated shifted tuples (a `ponytail:` note in the kernel).
   The gradient's own history (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`) is
   the template for the block kernel that replaces it.

   Gate (same test, same fixture): five-point FD of the 2e gradient
   ¼ Σ Γ ∂(pq|rs) at a fixed random symmetric P, built in the test from the
   existing first-derivative kernel (`_compute_eri_deriv_elem`).

   | Check | max \|FD − analytic\|, relative |
   |---|---|
   | ERI Hessian vs FD of the 2e gradient | 8.4e-12 |
   | Symmetry | 2.5e-16 |
   | Translational invariance | 4.6e-15 |

   Mutation check: giving the cross-centre ket shift the bra centre's
   exponent keeps the result symmetric and translationally invariant (both
   still pass) but fails the FD check at relative error 13, so only the FD
   comparison can catch it, and it does. The whole test takes 3 min 15 s,
   almost all of it the serial FD oracle (48 two-electron gradients).
7. **Derivative Fock matrices** G^x[P] in one pass over derivative quartets
   (3N·nb² memory). This is the step-1 idea on derivative integrals: 3N
   outputs read off each derivative quartet. Oracle: FD of
   `two_electron_fock(P)` at fixed P with the basis moved.
8. **3N CPHF on the block solve.** The right-hand side (F^x − ε S^x)_ai
   with the occupied–occupied S^x terms, all 3U columns through
   `gmres_batch` on `OrbitalHessian::apply`. Oracle: the assembled Hessian
   (step 9); there is no cheaper one for U^x.
9. **Assembly, driver and the decision.** `hessian analytic` in
   `%begin_geom`, returning into the same `HessianResult` /
   `vibrational_analysis`.
   - Gates: PySCF `hessian.RHF` on water and C1 H2O2, every Hessian
     element to ~1e-7 Ha/Bohr²; Planck's semi-numerical Hessian on every
     RHF frequency case to ~1e-5 (its step-size error).
   - Measurement: analytic against semi-numerical on C1 cyclohexane/6-31G
     (the `FREQUENCY_COST.md` fixture) and on a 30–40-atom molecule.
   - The default stays semi-numerical unless analytic wins single-node and
     at equal ranks.
10. **Symmetry-unique columns and MPI.** Response columns only for
    symmetry-unique atoms (the explicit part is cheap and computed whole;
    image columns come from D_R exactly as now). CPHF column blocks
    striped over ranks with `Mpi::Stripe` + `ScopedLocal`, as the
    displacements are today. Gate: symmetry on vs off, MPI vs serial,
    bitwise.
11. **Spherical, ECP and RI.** Spherical by the existing lift
    (`to_cartesian` at the integral skin, as the gradients do); ECP through
    libecpint's second derivatives (`ECPIntegrator::compute_hessian`
    contracts with a density; the U^x matrices need its derivative
    integrals). RI-JK needs 3c/2c second derivatives. Each is refused by
    name until it lands.

## Ruled out or deferred, with reasons

- **Building the Hessian integrals first** (the original order). The
  shared pass decides whether the Hessian pays, and it could be measured on
  the polarizability and Raman solves before any second-derivative
  integral existed.
- **A naive 3N-sequential CPHF as the end state.** At about 2× it does not
  beat MPI across displacements; part A is not optional.
- **A true block Krylov method** (one shared subspace for all right-hand
  sides). Lockstep independent solves already share every integral pass,
  which is where the cost is; a shared subspace saves iterations only when
  the right-hand sides are nearly dependent, and it complicates
  per-column convergence.
- **Analytic Hessians for MP2 and CC.** They need second-order response
  (Z-vector on top of U^x). The semi-numerical route stays their path.
- **Storing ERI second derivatives.** They are contracted on the fly; the
  9N² result is the only output.
- **Starting the Hessian from DFT**, although it is what users run. It
  adds the XC second derivatives, f_xc in the response (the KS stability
  analytic f_xc product exists, `docs/KS_STABILITY.md`) and grid-weight
  derivatives. Do it after RHF proves the shared-pass route. Step 4 covers
  KS only for the response solves.

## Not in this scope

- UHF Hessian (the UHF `OrbitalHessian` exists and batches already; it is
  the next scope after RHF), RKS/UKS Hessians, PCM, ROHF.
- Analytic dipole and polarizability derivatives. Once U^x exists they come
  almost free, as a follow-up to `docs/IR_RAMAN_SPECTRA.md`.
