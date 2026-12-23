# Block response, then an analytic RHF Hessian: what does each need, and when does the Hessian beat the semi-numerical one?

Answered 2026-12-02 (opened as a scope 2026-11-10). Status lives in
`vault/Status/`. It builds on `docs/FREQUENCY_COST.md`, which made the
semi-numerical Hessian as cheap as it gets without second derivatives.

## Answer

**An analytic RHF Hessian pays only if its coupled-perturbed solves share
one integral pass for all right-hand sides. With that pass it beats the
semi-numerical Hessian by 4–12× on one node and 6.3× at equal MPI ranks, and
it is exact where the semi-numerical one carries a 1e-5 step error.**

- **What it needs.** A block response solve: one batched Fock pass per
  iteration for every right-hand side, and a block GMRES that applies the
  operator once per iteration. On top of that, the Hessian needs:
  - the explicit second-derivative integrals (1e, nuclear attraction, ERI on
    a block kernel, ECP);
  - the 3N derivative Fock matrices;
  - one block CPHF over the symmetry-unique atoms' coordinates;
  - an assembly as PySCF's `hess_elec`.
- **Accuracy.** Every element equals PySCF's `hessian.RHF`:

  | Case | Max element difference (Ha/Bohr²) |
  |---|---|
  | water / Cartesian 6-31G\* | 3.3e-10 |
  | C1 H2O2 / Cartesian 6-31G\* | 7.8e-10 |
  | C1 H2O2 / spherical 6-31G\* | 5.3e-10 |
  | C1 CH3I / def2-SVP with the iodine ECP | 1.6e-10 |

  The semi-numerical Hessian is 8.4e-6 to 1.9e-5 off on the same molecules,
  its finite-difference step error. Frequencies from the two agree to
  0.07 cm⁻¹.
- **Speed**, whole frequency run on one node:

  | Molecule | Semi-numerical | Analytic |
  |---|---|---|
  | water 6-31G\* | 1.69 s | 0.14 s (12×) |
  | C1 H2O2 6-31G\* | 1.69 s | 0.39 s (4.3×) |
  | C1 cyclohexane 6-31G (18 atoms), 1 rank × 8 threads | 135.8 s | 20.2 s (6.7×) |
  | the same, 2 ranks × 4 threads | 137.1 s | 21.7 s (6.3×) |

  It wins on one node and at equal ranks, so it is the default: `hessian
  auto` takes it wherever it applies. It also gives IR intensities and,
  with `raman`, Raman activities from analytic dipole and polarizability
  derivatives, static or at a `laser_wavelength`
  (`docs/ANALYTIC_PROPERTY_DERIVATIVES.md`, `docs/ANALYTIC_DYNAMIC_RAMAN.md`),
  so the switch costs a frequency run none of its output.
- **Coverage.** Closed-shell RHF, Cartesian or spherical, with ECPs, with
  point-group symmetry, under MPI, and under RI-JK (fitted twins of the
  explicit ERI Hessian and the derivative Fock, `docs/RI_JK_HESSIAN.md`).
  UHF, and RKS and UKS with LDA, GGA and global hybrids on the default grid
  or finer, run too, with IR but not Raman
  (`docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md`). Everything else (ROHF, other
  functionals, coarser grids, dispersion, correlated methods, PCM, Raman
  outside RHF, RI-JK outside RHF) falls back to the semi-numerical Hessian
  under `hessian auto` and is refused by name under `hessian analytic`.

The shared pass pays on its own as well. Polarizability and Raman solve
three field directions per solve, and Raman does so at every displaced
geometry:

| Water 6-31G\*, 18 displacements | Raman, separate solves | Raman, block solve |
|---|---|---|
| RHF | 1.16 s (3.7× a frequency run) | 0.56 s (1.7×) |
| RKS B3LYP, unpruned 150 × 590 grid | 89.1 s (15×) | 18.8 s (2.8×) |
| One CPKS α, RKS B3LYP | 4.45 s | 1.25 s |

## Using it

`hessian` in `%begin_geom` picks the Hessian of frequency and
geomopt+frequency runs:

- `auto` (the default): analytic wherever it applies, semi-numerical
  otherwise, with a log line naming the reason;
- `analytic`: analytic, or an error naming what it cannot do;
- `numerical`: finite differences of analytic gradients, always.

One function, `analytic_hessian_refusal`, holds the list behind both the
fallback and the error. Both routes feed the same `vibrational_analysis`
and `vibrational_intensities`, so frequencies, normal modes, ZPE, symmetry
labels, IR and Raman are reported the same way. With symmetry on, the
Hessian is built in the reoriented frame.

Regression cases that exist to test the semi-numerical machinery (the Td
displacement count, the MPI displacement split, the IR/Raman analysis
pinned to PySCF quantities) say `hessian numerical`.

## Why the shared pass decides it

RHF (Pople, Krishnan, Schlegel, Binkley 1979; PySCF `hessian/rhf.py`). The
Hessian is two parts:

- **Explicit** (orbitals held fixed): Σ P h^{xy} + ¼ Σ Γ (pq|rs)^{xy}
  − Σ W S^{xy} + V_nn^{xy}, the gradient differentiated once more with P
  and W frozen (Γ = 2 P_pq P_rs − P_pr P_qs, as the gradient's).
- **Response:** the orbital response U^x to each coordinate x from the
  coupled-perturbed HF (CPHF) equations, contracted with the derivative Fock
  matrix F^x and overlap S^x.

The semi-numerical Hessian costs 6U gradients (U symmetry-unique atoms),
each a warm-started SCF of about 14 Fock builds plus a gradient pass: about
84U Fock builds.

The analytic one costs:

- one pass of second-derivative integrals;
- one pass of first-derivative integrals into 3N derivative Fock matrices;
- 3U CPHF solves of 10–15 operator applications each.

With one Fock build per application and per coordinate, that is 30–45U Fock
builds: at best a 2× win, which MPI across displacements already matches.
With all right-hand sides sharing one integral pass per iteration, an
iteration costs about one Fock build. The whole Hessian then costs about 15
Fock builds plus a few gradient passes regardless of N, and the gap grows
with system size. That is why the block response came first. It could be
measured on existing response solves before any Hessian integral existed,
and it paid there at once (the Raman table above).

The analytic Hessian also has no finite-difference noise floor:
grid-orientation and SCF convergence noise in differences of gradients
(`docs/DFT_DEFAULT_GRID_SCOPE.md` S4 measured it for DFT).

## How it works

### One integral pass for many densities

A batch is a list of channels `FockChannel {Pj, cj, Pk, ck}`
(`src/integrals/fock_accumulate.h`), each giving one output
`cj·J[Pj] + ck·K[Pk]`. Every integral is computed once and read by every
channel.

The batch is a terminal-accumulate mode of the shared fused loop
(`fused_fock_build`, `dens.channels`). Every engine, screening rule,
symmetry mode, the dense digestion and the MPI reduce apply to it
unchanged. The older modes are fixed channel sets: RHF `{P, 1, P, −½}`, each
UHF spin `{Pt, 1, Pσ, −1}`, raw J, raw K. A one-channel batch performs the
same floating-point operations as the combined RHF and UHF builds: the same
`(c·P)·v` products, dense weights ½·c_j and ¼·c_k, and bin count below
nb ≈ 720.

Entry points:

- `_compute_2e_fock_batch` (`src/integrals/base.h`), over
  `_compute_2e_fock_batch{,_auto}_direct` in OS, HGP and Rys;
- `SCF::fock_batch` (`src/scf/scf.cpp`) in the working basis, which lifts
  each distinct density to Cartesian once.

Under RI-JK, `SCF::fock_batch` builds each channel from the fitted J and K,
without a shared pass (the fitted build is already cheap). The two places
the Hessian differentiates the two-electron operator at fixed density, the
explicit ERI Hessian and the derivative Fock, have fitted twins picked on
`scf_ri_jk` (`docs/RI_JK_HESSIAN.md`).

### Block response solves

- `OrbitalHessian::apply(X)` and `minus(X)` (`src/post_hf/orbital_hessian.cpp`)
  apply (A + B) and (A − B) to every column of X in one `SCF::fock_batch`.
  The single-vector actions are the one-column case, so the MP2 Z-vector and
  SOSCF use the same code.
- `DFT::Response::gmres_batch` (`src/base/response_gmres.h`) runs k restarted,
  right-preconditioned GMRES solves in lockstep, one batched action per
  iteration for all active columns.
- `Properties::polarizability_from_response` hands all three field
  directions to one call (`SpinResponseSolver` takes k right-hand sides);
  `static_response_solver` and `frequency_response_solver` run `gmres_batch`.

**One operator application per GMRES iteration.** The single-RHS
`DFT::Response::gmres` applies the operator to each new Krylov direction and
again to the updated iterate, to check the true residual. Since A is linear,
A·x = A·x₀ + (A·Z)·y from products the solver already holds. `gmres_batch`
computes the residual that way. It spends a fresh application only to
confirm a column whose residual passes. If the confirmed residual disagrees
(drift), the column restarts from it. That halves the applications of every
response solve that uses it. The double-hybrid Z-vector keeps `gmres` and
its fresh-application check deliberately.

**KS: the f_xc kernel is the cost.** In one RKS B3LYP α on the 150 × 590 grid
(28 applications), the f_xc kernel took 2.08 s, J 0.018 s and K 0.023 s.

- `UKSXCKernel::apply_batch` (`src/dft/analytic_hessian.cpp`) handles k trial
  pairs per grid pass, threaded.
  - Each block's contribution for every trial is one product, φᵀ[½ φ∘c + p],
    and the output is Z + Zᵀ. The LDA term is symmetric, so half of it plus
    its transpose restores it, and the GGA pair is already a transpose pair.
  - Blocks go round-robin into fixed bins summed in bin order, so the result
    does not depend on the thread count.
  - `apply` is the one-trial case.
- `build_uks_orbital_hessian_pair_op` (`src/dft/ks_orbital_hessian.cpp`)
  applies (A + B) to every column of one block and (A − B) to every column
  of another. J and both halves' full-range K come from one Coulomb pass
  (channels `{dPt, 1, dPσ, −c_fr}` and `{−, −, Dσ, c_fr}`), short-range K
  from one more. `build_uks_orbital_hessian_batch_op` is its (A + B)-only
  case, and the single-vector builders (SOSCF, stability) wrap that;
  `build_spin_conserving_ks_hessian` prepares the kernel once for every form.
- A failed kernel application returns NaN, which the solvers report.

### Derivative integrals and translational invariance

The derivative integrals use the AM shift rule D_q φ_e = 2ζ φ_{e+q} − e_q φ_{e−q},
each shift weighted by its own centre's exponent. Twice on one centre,

    D_p D_q φ_e = 4ζ² φ_{e+p+q} − 2ζ(e_p + δ_pq) φ_{e+q−p}
                  − 2ζ e_q φ_{e+p−q} + e_q (e_p − δ_pq) φ_{e−p−q},

and on two centres s ≠ t

    D^s_p D^t_q = 4ζ_s ζ_t (s+p, t+q) − 2ζ_s e_{t,q} (s+p, t−q)
                  − 2ζ_t e_{s,p} (s−p, t+q) + e_{s,p} e_{t,q} (s−p, t−q).

Translational invariance removes every redundant derivative (all in
`src/integrals/os.cpp`, Cartesian AOs, Coulomb kernel):

| Function | Computes | Invariance used |
|---|---|---|
| `_compute_1e_deriv2_AA` | d²S, d²T, both derivatives on the bra centre | S, T depend on A − B: AB = −AA, BB = AA |
| `_compute_nuclear_deriv2` | one nucleus's attraction: blocks AA, AB, BB | ∂_C = −(∂_A + ∂_B): CC = AA + AB + ABᵀ + BB, AC = −(AA + AB), BC = −(ABᵀ + BB) |
| `_compute_eri_deriv2_elem` | one Coulomb quartet, 9 × 9 over centres A, B, C, per component (the reference and the fallback) | ∂_D = −(∂_A + ∂_B + ∂_C); the 12 × 12 block is (T ⊗ I) M (T ⊗ I)ᵀ |
| `_compute_1e_first_derivatives` | S^x and h^x = T^x + V^x for every coordinate | from the first-derivative kernels |
| `_compute_1e_hessian` | Σ P h^{xy} − Σ W S^{xy} (3N × 3N) | — |
| `_compute_eri_hessian` | ¼ Σ Γ ∂²(pq|rs) (3N × 3N) | — |

`_compute_eri_hessian` uses the gradient's shell-group block traversal
(`accumulate_block_eri_gradient`, `src/gradient/two_electron_gradient.h`):
the same AO quartets, Γ permutation sum, ¼ factor and Schwarz screening. The
Hessian contractions are threaded over fixed bins summed in order.

### The ERI second-derivative block kernel

`HgpDeriv2BlockKernel` (`src/integrals/hgp_deriv2_block_eri.h`) is the
gradient's `HgpDerivBlockKernel` one order up. Every second-derivative term
is a monomial of degree ≤ 2 in the exponents times an integer factor of the
component, so for a whole shell quartet it runs:

- one VRR per primitive quartet to (L_AB+2 | L_CD+2), in lanes;
- ten contractions of it, weights 1, 2α, 2β, 2γ, 4α², 4β², 4γ², 4αβ, 4αγ, 4βγ
  (α, β, γ the A, B, C exponents);
- 21 HRRs (`hgp_block::hrr`):
  - per centre, the quartet raised by 2 (weight ζ²), unshifted (ζ) and
    lowered by 2 (1);
  - per centre pair, the four (±1, ±1) quartets (ζ_sζ_t, ζ_s, ζ_t, 1).

  Lowered quartets below L = 0 have zero coefficients and are skipped.

`deriv2()` reads each component's 9 × 9 block from those, with the unraised
component norm (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`, invariant 8).
`_compute_eri_hessian` prepares it at the first surviving component of each
block. It declines only L_A + L_B > 10 (`hgp_block::kMaxL` after the +2
raise), and those blocks run per component. On H2O2 / 6-31G\* it takes the
explicit ERI Hessian from 5.68 s (per component) to 0.115 s, below the
0.17 s of a whole RHF gradient run.

### Derivative Fock matrices

`_compute_derivative_fock` (`src/integrals/os.cpp`) gives G^x[P] = J^x − ½K^x
for every coordinate at fixed P. A derivative integral keeps the ERI's
8-fold index symmetry. So each unique quartet's 12 derivatives go through
the batch's orbit accumulator (`channel_accumulate`, one channel
`{P, 1, P, −½}`) into the output of their own coordinate: the batched-Fock
idea applied to derivative integrals. The integrals come from the gradient's
derivative block chain (`AutoDerivKernel`).

Fixed bins each hold all 3N outputs. Their count falls (down to one) once
64 × 3N × nb² doubles pass 256 MB, a ceiling noted in the code.

### The response

`solve_nuclear_response` (`src/freq/analytic_hessian.cpp`) solves, for every
requested coordinate at once,

    (e_a − e_i) U_ai + [G(dP_U)]_ai
        = −(F^x_ai − e_i S^x_ai) + 2 [C_vᵀ G(C_o S^x_oo C_oᵀ) C_o]_ai,

with F^x = h^x + G^x[P], G = J − ½K, and the occupied–occupied block fixed
by orthonormality at U_oo = −½ S^x_oo.

- The left side is `OrbitalHessian::apply`: its G(2(D + Dᵀ)) is the response
  density of a vo rotation.
- The last term is the oo block's own response, for all coordinates in one
  batched pass.
- All right-hand sides go through one `gmres_batch`.

The convention is PySCF's `hessian.rhf.solve_mo1` / `cphf.solve_withs1`,
whose `mo1` includes the oo block; moving its response to the right gives
the last term.

### Assembly

`analytic_rhf_hessian` adds:

- the explicit 1e and ERI terms;
- the nuclear repulsion Hessian (`nuclear_repulsion_hessian`, closed form);
- the response as PySCF's `hess_elec` contracts it, with D1^y = C U_full^y C_oᵀ:

      4 Σ F^x ∘ D1^y − 4 Σ S^x ∘ (C U^y ε_o C_oᵀ) − 2 Σ S^x_oo ∘ e1^y,
      e1^y_ij = F^y_ij + [C_oᵀ G(dP^y) C_o]_ij − ½ S^y_ij (ε_i + ε_j),

  with G(dP^y) for all solved columns in one batched pass.

The response terms are not symmetric one by one, but the total must be. The
asymmetry before symmetrizing is logged as a check (≤ 1.0e-10 Ha/Bohr² on
every fixture). `compute_analytic_hessian` passes the result to
`vibrational_analysis`.

### Symmetry-unique columns

`analytic_rhf_hessian` solves the CPHF and assembles the response only for
the coordinates of one atom per symmetry orbit (`symmetry_orbits`, shared
with the semi-numerical Hessian). Every term of the assembled, not yet
symmetrized, H is covariant. So H = D_R H D_Rᵀ holds column by column, and
`fill_symmetry_images` builds each image atom's columns from its
representative's. On CH4/Td that is 6 CPHF columns instead of 15, and the
assembled matrix is symmetric to 5e-13 before symmetrizing. The explicit
terms are computed whole, since they are cheap.

### MPI

The work splits where the cost is, the integral passes:

- The explicit ERI Hessian and the derivative Fock matrices give each rank
  a round-robin share of the bra group pairs (`Mpi::Stripe`) and sum with
  one allreduce.
- Every batched Fock pass of the CPHF and the assembly is a fused-loop
  build, which already splits over ranks as direct SCF does.

The 1e terms, the ECP terms and the dense algebra stay replicated. The
result is not bitwise equal to serial: the rank-ordered reductions move the
Hessian elements by ≤ 3.5e-14 (H2O2, 3 ranks). That is below every printed
digit.

On one node, two ranks gain nothing over one for either method, because
the threads already use the cores. The semi-numerical Hessian's
displacements split perfectly up to 6U ranks. The analytic one's integral
passes split with one reduction each.

### Spherical basis and ECPs

**Spherical.** All derivative integrals stay Cartesian. The spherical
transform is per shell and does not depend on the geometry, so it commutes
with ∂_x.

- S^x and F^x go to the working basis (`to_working`), where the CPHF, the
  batched Fock passes and the assembly run on the SCF's own orbitals.
- P and W go to Cartesian (`to_cartesian`) for the explicit terms and
  G^x[P].
- In Cartesian mode both conversions return their input unchanged.

**ECPs.** Both terms come from libecpint's shell-pair derivatives over the
bra, ket and ECP centres:

- `ECP::_compute_ecp_first_derivatives` adds the 3N matrices ∂U/∂x to h^x.
- `ECP::_compute_ecp_hessian` adds Σ P ∂²U/∂x∂y.

libecpint's 45 second-derivative blocks are meant to be added to their
centres' atom blocks, which stays exact when centres coincide
(`pack_second_derivatives` folds those cases). So a mixed block XY goes to
(X, Y) and its transpose to (Y, X). V_ne and V_nn already use Z − n_core.
The run checks basis L + 2 against `LIBECPINT_MAX_L`.

## Validation

PySCF references come from `tests/pyscf/analytic_hessian_references.py`:
PySCF 2.15.0 `hessian.RHF` on Planck's GBS files (ECPs included), with
CODATA 2018 Bohr and `mol.cart` following `basis_type`.

| Gate | What it checks | Result |
|---|---|---|
| `{water,h2o2}_rhf_analytic_hessian_631gd` | every element, Cartesian 6-31G\* | 3.3e-10, 7.8e-10 Ha/Bohr²; pinned at 5e-9 |
| `h2o2_rhf_analytic_hessian_spherical_631gd` | every element, spherical 6-31G\*, C1 | 5.3e-10; pinned at 5e-9 |
| `ch3i_rhf_analytic_hessian_def2svp_ecp` | every element, C1 CH3I / spherical def2-SVP, iodine ECP | 1.6e-10; pinned at 5e-9 |
| same molecules, semi-numerical | every element against PySCF | 8.4e-6, 1.9e-5 (step error) |
| analytic vs semi-numerical frequencies | water, H2O2, cyclohexane | ≤ 0.07 cm⁻¹ |
| `water_rhf_analytic_hessian_631gd_symm` | symmetry on (C2v, reoriented frame) | equal to symmetry off, same labels |
| `ch4_rhf_analytic_hessian_631gd_symm` | Td, response for 2 of 5 atoms (6 of 15 columns), images from C3 and S4 | frequencies equal to symmetry off to every printed digit |
| `h2o2_rhf_analytic_hessian_mpi_smoke` | 2 and 3 ranks against serial | frequencies and ZPE at atol 0; elements ≤ 3.5e-14 |
| `water_uhf_raman_analytic_hessian_rejected` | UHF with Raman refused by name (the UHF Hessian itself: ANALYTIC_UHF_KS_HESSIAN_SCOPE.md) | pass |
| `planck-hessian-terms` (C1 H2O2 / Cartesian 6-31G\*, d shells so shifts reach L = 4; five-point FD at h = 1e-3 Bohr) | S^x vs FD of S | 1.1e-12 relative |
| | h^x vs FD of T + V | 1.3e-11 |
| | explicit 1e Hessian vs FD of the 1e gradient at fixed P, W | 2.3e-12 |
| | explicit ERI Hessian vs FD of the 2e gradient at fixed P | 8.4e-12 |
| | derivative Fock matrices vs FD of J − ½K at fixed P | 3.8e-12 |
| | symmetry and translational invariance of each | ≤ 5e-15 |
| | ERI block kernel vs per-component, every component, water 6-31G\*, cc-pVDZ, cc-pVTZ (sampled) | ≤ 5.7e-15, none declined |
| | ERI Hessian bitwise at 1, 2, 4, 8 threads (`HESSIAN_TERMS_QUICK=1`) | identical |
| `planck-fock-accumulate`, `check_batch_builders` | each batch channel equals its single-density build (RHF, raw J, both UHF spins, raw K of an antisymmetric density) on OS, HGP, Rys, Auto, with and without integral-symmetry ops | bitwise, or ≤ 3.3e-15 |
| regression cases on the batched operators | 74 spectroscopy, polarizability, MP2-gradient, MP2 geometry/frequency and SOSCF cases; 65 KS polarizability, Raman, TDDFT, KS stability and KS SOSCF cases | all pass |

The response U^x has no oracle of its own; the PySCF comparison of the
assembled Hessian is its test. Neither do the ECP derivative matrices; the
CH3I comparison covers both ECP terms at once.

Every finite-difference gate fails a deliberate error:

- Dropping the cross terms from the nuclear CC block fails the 1e check at
  relative error 31.
- Giving the ERI cross-centre shift the wrong exponent leaves the Hessian
  symmetric and translationally invariant, so both structural checks pass,
  but it fails the FD check at 13.
- Using −K for −½K in the derivative Fock matrices keeps invariance but
  fails the FD check at 0.35.

Structural checks are necessary but cheap to satisfy; the value comparisons
prove the derivatives.

`planck-hessian-terms` takes about 4 minutes, almost all in the serial
per-component references. It links the Boys library
(`require_boys_library`), as every integral test that reaches a
Boys-function kernel must.

Not established by the cases:

- Bitwise equality of the MP2 Z-vector and SOSCF through the one-column
  batch (expected from the one-channel argument above).
- RI-JK response cases may move at roundoff (`build_ri_j − ½ build_ri_k`
  replaces `build_ri_fock_rhf`).
- The KS kernel's summation order moves TDDFT, stability and SOSCF at
  roundoff, within every pin.

## Cost

- **Explicit ERI Hessian**, H2O2 / 6-31G\*: 0.115 s on 8 threads (0.753 s on
  one, 6.5× parallel speedup).
- **Derivative Fock matrices**, same molecule: 0.032 s.
- **Whole frequency runs:** the speed table under Answer. Cyclohexane was
  first measured at 20.8 s against 143.8 s, before the symmetry and MPI
  work; the table holds the 2026-12-02 re-measurement.

Two questions wait on a larger molecule showing where the time goes: a
ratio against the gradient's 2e pass alone, and a Rys variant of the
second-derivative kernel (the gradient's G3 crossover).

## Ruled out, with reasons

- **Building the Hessian integrals before the shared pass.** The shared
  pass decides whether the Hessian pays, and it could be measured on
  existing response solves first.
- **A 3N-sequential CPHF.** At about 2× it does not beat MPI across
  displacements.
- **Striping CPHF columns over ranks** under `ScopedLocal`, as the
  semi-numerical Hessian stripes its displacements. This was the plan, and
  it would not speed anything up. One iteration costs about one integral
  pass however many columns it carries, so every rank would still compute
  every integral. The integral passes are split instead.
- **A true block Krylov method** (one shared subspace for all right-hand
  sides). Lockstep solves already share every integral pass, which is where
  the cost is. A shared subspace saves iterations only when the right-hand
  sides are nearly dependent, and it complicates per-column convergence.
- **Analytic Hessians for MP2 and CC.** They need second-order response
  (Z-vector on top of U^x). The semi-numerical route stays their path.
- **Storing ERI second derivatives.** They are contracted on the fly; the
  9N² result is the only output.
- **Starting the Hessian from DFT**, although it is what users run. It adds
  the XC second derivatives, f_xc in the response (the analytic f_xc
  product exists, `docs/KS_STABILITY.md`) and grid-weight derivatives. It
  follows once RHF proves the route; KS shares only the response machinery.

## Not done

- **A larger and a multi-node measurement.** A 30–40-atom molecule and a
  multi-node run would confirm the trend behind the default; neither gates
  it.
- **The dynamic polarizability's two passes.** (A + B) and (A − B) are
  applied as two batched passes per iteration; one pass could carry both
  channel sets.

## Not in this scope

- UHF Hessian (the UHF `OrbitalHessian` exists and batches already; it is
  the next scope after RHF), RKS/UKS Hessians, PCM (cavity second
  derivatives), ROHF.
- The analytic dipole and polarizability derivatives themselves (IR and
  Raman on this path): answered in `docs/ANALYTIC_PROPERTY_DERIVATIVES.md`.

## Step numbers cited in the code

The work came in steps that code comments, tests and other docs cite by
number:

| Step | Piece | Where |
|---|---|---|
| 1 | Batched integral pass | `fock_accumulate.h`, `fused_fock.h`, `base.h`, `SCF::fock_batch` |
| 2 | Batched orbital-Hessian actions, block GMRES | `OrbitalHessian::apply/minus`, `gmres_batch` |
| 3 | Polarizability and Raman on the block solve | `polarizability.cpp` |
| 4 | Batched KS J/K and f_xc actions | `ks_orbital_hessian.cpp`, `UKSXCKernel::apply_batch` |
| 5 | 1e derivative matrices, explicit 1e Hessian | `os.cpp` |
| 6 | Explicit ERI Hessian | `os.cpp` |
| 6b | ERI second-derivative block kernel | `hgp_deriv2_block_eri.h` |
| 7 | Derivative Fock matrices | `_compute_derivative_fock` |
| 8 | CPHF on the block solve | `solve_nuclear_response` |
| 9 | Assembly and driver | `analytic_rhf_hessian`, `hessian analytic` |
| 10 | Symmetry-unique columns and MPI | `symmetry_orbits`, `fill_symmetry_images`, `Mpi::Stripe` |
| 11 | Spherical basis and ECPs | `to_working`/`to_cartesian`, `ECP::_compute_ecp_{first_derivatives,hessian}` |
