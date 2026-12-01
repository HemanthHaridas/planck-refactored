# Block response, then an analytic RHF Hessian: what does each need, and when does the Hessian beat the semi-numerical one?

Scope, open. Status lives in `vault/Status/`. It builds on
`docs/FREQUENCY_COST.md`, which made the semi-numerical Hessian as cheap as
it gets without second derivatives.

## Answer so far

**An analytic RHF Hessian pays only if its coupled-perturbed solves share
one integral pass for all right-hand sides. Planck now has that shared
pass, a block response solve, and it already pays in polarizability and
Raman.** Response solves read each integral (and, for KS, each grid point)
once per iteration for every right-hand side. The GMRES under them applies
the operator once per iteration.

| Water 6-31G\*, 18 displacements | Raman, separate solves | Raman, block solve |
|---|---|---|
| RHF | 1.16 s (3.7× a frequency run) | 0.56 s (1.7×) |
| RKS B3LYP, unpruned 150 × 590 | 89.1 s (15×) | 18.8 s (2.8×) |
| One CPKS α, RKS B3LYP | 4.45 s | 1.25 s |

**The Hessian's explicit terms exist and are exact.** The 1e derivative
matrices S^x and h^x, the explicit 1e Hessian and the explicit ERI Hessian
equal five-point finite differences on C1 H2O2 / 6-31G\* to ≤ 1.3e-11
relative. They are not yet fast: the explicit ERI Hessian runs per
component and costs over 100× the gradient's first-derivative pass, so a
block kernel (step 6b) has to land before the timing decision. What remains
besides it is the derivative Fock matrices, the 3N CPHF, and assembly,
where the measurement against the semi-numerical Hessian decides the
default.

| Step | Piece | State |
|---|---|---|
| **A. Block response** | | |
| 1 | Batched integral pass | built |
| 2 | Batched orbital-Hessian actions, block GMRES | built |
| 3 | Polarizability and Raman on the block solve | built |
| 4 | Batched KS J/K and f_xc actions | built |
| **B. Analytic RHF Hessian** | | |
| 5 | 1e derivative matrices and explicit 1e Hessian | built |
| 6 | Explicit ERI Hessian | built (per component, correctness first) |
| 6b | Block kernel for the ERI second derivatives | open; before step 9's measurement |
| 7 | Derivative Fock matrices G^x[P] | next |
| 8 | 3N CPHF on the block solve | open |
| 9 | Assembly, driver, and the measurement that decides the default | open |
| 10 | Symmetry-unique columns and MPI | open |
| 11 | Spherical, ECP and RI | open |

## The bar the Hessian has to clear

The semi-numerical Hessian costs 6U gradients (U symmetry-unique atoms),
each a warm-started SCF of about 14 Fock builds plus one gradient pass:
about **84U Fock builds + 6U gradient passes**, split across MPI ranks. An
analytic RHF Hessian replaces that with:

- one pass of second-derivative integrals contracted with P⊗P,
- one pass of first-derivative integrals scattered into 3N derivative Fock
  matrices, and
- 3U coupled-perturbed HF solves, each about 10–15 orbital-Hessian actions.

With one Fock build per action and per coordinate, the CPHF part is
30–45U Fock builds. Add the integral passes and that is at best a 2× win,
which MPI across displacements already matches on a few nodes. If all 3U
right-hand sides share one pass per CPHF iteration, an iteration costs
about one Fock build, the whole Hessian costs roughly 15 Fock builds plus a
few gradient passes regardless of N, and the gap grows linearly with system
size. That is why the shared pass comes first: it decides whether the rest
pays, and it can be measured on response solves that already exist.

The analytic Hessian also removes the finite-difference noise floor:
grid-orientation and SCF convergence noise in differences of gradients
(`docs/DFT_DEFAULT_GRID_SCOPE.md` S4 measured it for DFT).

## Part A: the block response solve

### One integral pass for many densities (step 1)

A batch is a list of channels `FockChannel {Pj, cj, Pk, ck}`
(`src/integrals/fock_accumulate.h`), each giving one output
`cj·J[Pj] + ck·K[Pk]`. Every integral is computed once and read by every
channel. The batch is a terminal-accumulate mode of the shared fused loop
(`fused_fock_build`, `dens.channels`), so every engine, screening rule,
symmetry mode, the dense digestion and the MPI reduce apply to it unchanged.
Every older mode is a fixed channel set: RHF `{P, 1, P, −½}`, UHF
`{Pt, 1, Pσ, −1}`, raw J, raw K. Those single-density paths are unchanged.

Entry points: `_compute_2e_fock_batch` (`src/integrals/base.h`), over
`_compute_2e_fock_batch{,_auto}_direct` in OS, HGP and Rys;
`SCF::fock_batch` (`src/scf/scf.cpp`) in the working basis, which lifts each
distinct density to Cartesian once. Under RI-JK, `SCF::fock_batch` builds
each channel from the fitted J and K, with no shared pass (the fitted build
is already cheap).

A one-channel batch performs the same floating-point operations as the
combined RHF and UHF builds: the same `(c·P)·v` products, dense weights
½·c_j and ¼·c_k, and the same bin count below nb ≈ 720.

### Batched operators and the block GMRES (steps 2–3)

- `OrbitalHessian::apply(X)` and `minus(X)` (`src/post_hf/orbital_hessian.cpp`)
  apply (A + B) and (A − B) to every column of X in one `SCF::fock_batch`.
  The single-vector actions are the one-column case, so the MP2 Z-vector and
  SOSCF use the same code.
- `DFT::Response::gmres_batch` (`src/dft/response_gmres.h`) runs k restarted,
  right-preconditioned GMRES solves in lockstep, one batched action per
  iteration for all active columns.
- `Properties::polarizability_from_response` hands all three field
  directions to one solver call (`SpinResponseSolver` takes k right-hand
  sides); `static_response_solver` and `frequency_response_solver` run
  `gmres_batch`.

**One action per GMRES iteration, not two.** The single-RHS
`DFT::Response::gmres` applies the operator to each new Krylov direction and
again to the updated iterate, to check the true residual. Since A is linear,
A·x = A·x₀ + (A·Z)·y from products the solver already holds. `gmres_batch`
computes the residual that way and spends a fresh action only to confirm a
column whose residual passes; if the confirmed residual fails (drift), the
column restarts from it. Response solves on `gmres` paid about 2× the actions
they needed. The double-hybrid Z-vector keeps `gmres` and its fresh-action
check deliberately.

The dynamic solve still applies (A + B) and (A − B) as two batched passes
per iteration; one pass could carry both channel sets.

### KS: the f_xc kernel dominates (step 4)

In the KS (A + B) action, the f_xc kernel on the grid is almost all the
cost. For one RKS B3LYP α on the 150 × 590 grid (28 actions): kernel
2.08 s, J 0.018 s, K 0.023 s. The kernel's loop over 128-point blocks ran
serially and re-read the AO values for every vector.

- `UKSXCKernel::apply_batch` (`src/dft/analytic_hessian.cpp`) handles k trial
  pairs per grid pass. Each block's contribution for every trial comes from
  one product, φᵀ[½ φ∘c + p], and the output is Z + Zᵀ. Blocks go round-robin
  into fixed bins, each bin in increasing block order, and the bins are
  summed in bin order, so the result does not depend on the thread count.
  `apply` is the one-trial case.
- `build_uks_orbital_hessian_batch_op` and
  `build_uks_orbital_hessian_minus_batch_op` (`src/dft/ks_orbital_hessian.cpp`)
  apply (A + B) and (A − B) to every column. J and the full-range K of every
  column and spin come from one Coulomb pass (channels `{dPt, 1, dPσ, −c_fr}`),
  the short-range K from one more. The single-vector builders (SOSCF,
  stability) wrap them.
- `build_spin_conserving_ks_hessian` prepares the kernel once for both forms.

A failed kernel action returns NaN, which the solvers report. (The
single-vector operator used to return a zero vector silently.)

## Part B: the analytic RHF Hessian

### Formula and reference

RHF (Pople, Krishnan, Schlegel, Binkley 1979; PySCF `hessian/rhf.py`). The
Hessian is two parts:

- **Explicit** (orbitals held fixed): Σ P h^{xy} + ½ Σ P P (μν||λσ)^{xy}
  − Σ W S^{xy} + V_nn^{xy}. This is the gradient differentiated once more
  with P and W frozen.
- **Response**: the orbital response U^x to each coordinate x, from the
  CPHF equations A U^x = −(F^x − ε S^x)_vo. Its occupied–occupied block is
  fixed by orthonormality, U^x_ij = −½ S^x_ij. The response contracted with
  the derivative Fock F^y and S^y gives the second part.

Take the assembly, signs and occupied–occupied terms term by term from
PySCF's `partial_hess_elec`, `make_h1`, `solve_mo1` and `hess_elec`. PySCF
2.15.0 is in `tests/pyscf/.venv` with `hessian.RHF`.

### Built: the explicit terms (steps 5–6)

All in `src/integrals/os.cpp`, Cartesian AOs, Coulomb kernel, by the AM
shift rule D_q φ_a = 2ζ φ_{a+q} − a_q φ_{a−q} applied to the existing
primitive kernels (`_st_raw`, `_os_nuclear_primitive`, `_os_eri_primitive`),
each shift weighted by its own centre's exponent. Translational invariance
removes every redundant derivative:

| Function | Computes | Invariance used |
|---|---|---|
| `_compute_1e_deriv2_AA` | d²S, d²T, both derivatives on the bra centre | S, T depend on A − B: AB = −AA, BB = AA |
| `_compute_nuclear_deriv2` | one nucleus's attraction, blocks AA, AB, BB | ∂_C = −(∂_A + ∂_B): CC = AA + AB + ABᵀ + BB, AC = −(AA + AB), BC = −(ABᵀ + BB) |
| `_compute_eri_deriv2_elem` | one Coulomb quartet, 9 × 9 over centres A, B, C | ∂_D = −(∂_A + ∂_B + ∂_C); the 12 × 12 block is (T ⊗ I) M (T ⊗ I)ᵀ |
| `_compute_1e_first_derivatives` | S^x and h^x = T^x + V^x for every coordinate | from the existing first-derivative kernels |
| `_compute_1e_hessian` | Σ P h^{xy} − Σ W S^{xy} (3N × 3N) | — |
| `_compute_eri_hessian` | ¼ Σ Γ ∂²(pq|rs), Γ = 2 P_pq P_rs − c_x P_pr P_qs | — |

The two Hessian contractions are threaded over fixed bins summed in order.
`_compute_eri_hessian` uses the gradient's quartet walk, Γ permutation sum
and ¼ factor (`src/gradient/two_electron_gradient.h`) and Schwarz
screening. `_compute_eri_deriv2_elem` is written for correctness: up to four
primitive ERIs per derivative entry and no reuse of repeated shifted tuples.
Step 6b replaces it.

The nuclear repulsion Hessian joins at assembly (step 9); the ECP term at
step 11.

### 6b. A block kernel for the ERI second derivatives

**Why.** On C1 H2O2 / 6-31G\* the per-component explicit ERI Hessian takes
5.68 s on 8 threads. The whole production RHF gradient run takes 0.17 s, no
more than the energy run (0.13–0.20 s), so the gradient's first-derivative
pass, on its block kernels, is well under 0.05 s. The second-derivative pass
is over 100× it. Per primitive quartet and component, the current kernel
evaluates up to 4 full primitive ERIs (each its own Boys call and VRR) for
each of the 45 unique (centre, direction) pairs.

**Design: the G3 block kernel, one order up.** `HgpDerivBlockKernel`
(`src/integrals/hgp_deriv_block_eri.h`) runs one VRR per primitive quartet
to (L_AB+1 | L_CD+1), contracts it four ways (weights 1, 2α, 2β, 2γ), and
HRRs each raised or lowered shell quartet. Every second-derivative term is a
monomial of degree ≤ 2 in the exponents of the shifted centres, times an
integer AM factor applied after contraction:

- one VRR per primitive quartet to (L_AB+2 | L_CD+2);
- contracted ten ways, with weights 1, α, β, γ, α², β², γ², αβ, αγ, βγ
  (the 2s folded in);
- one HRR (`hgp_block::hrr`) per shifted shell quartet: A or B raised or
  lowered twice, or once each, on the bra, and the same with C on the ket;
- the 9 × 9 (A, B, C) block per component from those, the D blocks by
  ∂_D = −(∂_A + ∂_B + ∂_C) as now.

It enters `_compute_eri_hessian` the way the derivative chain enters the
gradient: per shell-group block, with blocks it declines (beyond
`hgp_block::kMaxL` after the +2 raise) on the per-component kernel. Apply
the unraised component norm, as the first-derivative kernels do
(`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`, invariant 8).

**Gates.**

- Every component of every block against the per-component
  `_compute_eri_deriv2_elem`, on water 6-31G\*, cc-pVDZ and cc-pVTZ (d and f
  shells), relative to the sweep's largest derivative, not per block (a
  symmetry-zero block gives O(1) relative roundoff).
- `planck-hessian-terms` unchanged with the block path.
- Identical at 1, 2, 4 and 8 threads.

**Measurement and target.** The ERI Hessian on H2O2 / 6-31G\* and on
4 H2O / 6-31G\* against the gradient's 2e pass on the same molecule. With a
+2 raise and ten accumulators instead of +1 and four, expect a small
multiple of the first-derivative pass, roughly 3–5×. A Rys variant (the G3
crossover) only if the measurement shows HGP losing on high-L blocks.

**When.** Before step 9's timing decision, which is meaningless with the
per-component kernel. Steps 7 and 8 do not depend on it.

### Remaining steps

Cartesian RHF, no ECP, no PCM, no RI until step 11. Each step has its own
oracle before anything is assembled.

7. **Derivative Fock matrices** G^x[P] in one pass over derivative quartets
   (3N·nb² memory): the step-1 idea on derivative integrals, 3N outputs read
   off each derivative quartet. Build it on the gradient's existing
   first-derivative block kernel chain (`AutoDerivKernel`,
   `src/integrals/auto_deriv_block_eri.h`) from the start, not on the
   per-component `_compute_eri_deriv_elem`, so it does not need a second
   speed step. Oracle: FD of `two_electron_fock(P)` at fixed P with the
   basis moved.
8. **3N CPHF on the block solve.** The right-hand side (F^x − ε S^x)_ai,
   from h^x (step 5) and G^x (step 7), with the occupied–occupied S^x terms;
   all 3U columns through `gmres_batch` on `OrbitalHessian::apply`. Oracle:
   the assembled Hessian (step 9); there is no cheaper one for U^x.
9. **Assembly, driver and the decision.** `hessian analytic` in
   `%begin_geom`, returning into the same `HessianResult` /
   `vibrational_analysis`.
   - Gates: PySCF `hessian.RHF` on water and C1 H2O2, every element to
     ~1e-7 Ha/Bohr²; Planck's semi-numerical Hessian on every RHF frequency
     case to ~1e-5 (its step-size error).
   - Measurement (after step 6b): analytic against semi-numerical on C1
     cyclohexane/6-31G (the `FREQUENCY_COST.md` fixture) and on a
     30–40-atom molecule.
   - The default stays semi-numerical unless analytic wins single-node and
     at equal ranks.
10. **Symmetry-unique columns and MPI.** Response columns only for
    symmetry-unique atoms (the explicit part is cheap and computed whole;
    image columns come from D_R, as the semi-numerical fill does). CPHF
    column blocks striped over ranks with `Mpi::Stripe` + `ScopedLocal`, as
    the displacements are today. Gate: symmetry on vs off, MPI vs serial,
    bitwise.
11. **Spherical, ECP and RI.** Spherical by the existing lift (`to_cartesian`
    at the integral skin, as the gradients do). ECP through libecpint's
    second derivatives (`ECPIntegrator::compute_hessian` contracts with a
    density; the U^x matrices need its derivative integrals). RI-JK needs
    3c/2c second derivatives. Each is refused by name until it lands.

## Gates

| Gate | What it checks | Result |
|---|---|---|
| `planck-fock-accumulate`, `check_batch_builders` | each batch channel equals its single-density build (RHF, raw J, both UHF spins, raw K of an antisymmetric density) on OS, HGP, Rys, Auto; water STO-3G and 6-31G\*; with and without integral-symmetry ops | bitwise, or ≤ 3.3e-15 |
| `planck-hessian-terms` (C1 H2O2 / Cartesian 6-31G\*, d shells so shifts reach L = 4; five-point FD at h = 1e-3 Bohr) | S^x vs FD of S | 1.1e-12 relative |
| | h^x vs FD of T + V | 1.3e-11 |
| | explicit 1e Hessian vs FD of the 1e gradient at fixed P, W | 2.3e-12 |
| | explicit ERI Hessian vs FD of the 2e gradient at fixed P (built from `_compute_eri_deriv_elem`) | 8.4e-12 |
| | both Hessians symmetric and translationally invariant | ≤ 5e-15 |
| Regression cases on the batched operators | 74 spectroscopy, polarizability, MP2-gradient, MP2 geometry/frequency and SOSCF cases; 65 KS polarizability, Raman, TDDFT, KS stability and KS SOSCF cases | all pass |

Each finite-difference gate was checked against a deliberate error: dropping
the cross terms from the nuclear CC block fails the 1e check at relative
error 31; giving the ERI cross-centre shift the wrong exponent keeps
symmetry and invariance but fails the ERI check at relative error 13.
`planck-hessian-terms` takes about 3.5 minutes, almost all in the serial FD
oracle, and prints the ERI Hessian's own time. It links the Boys library (`require_boys_library`), as every
integral test that reaches a Boys-function kernel must.

Two things the regression cases do not establish. Bitwise equality of the
MP2 Z-vector and SOSCF through the one-column batch (expected from the
argument in step 1) was not checked separately. RI-JK cases may move at
roundoff, since `build_ri_j − ½ build_ri_k` replaces `build_ri_fock_rhf`, and
the KS kernel's new summation order moves TDDFT, stability and SOSCF at
roundoff, within every pin.

## Ruled out or deferred, with reasons

- **Building the Hessian integrals before the shared pass.** The shared
  pass decides whether the Hessian pays, and it could be measured on
  existing response solves first.
- **A 3N-sequential CPHF as the end state.** At about 2× it does not beat
  MPI across displacements.
- **A true block Krylov method** (one shared subspace for all right-hand
  sides). Lockstep solves already share every integral pass, which is where
  the cost is; a shared subspace saves iterations only when the right-hand
  sides are nearly dependent, and it complicates per-column convergence.
- **Analytic Hessians for MP2 and CC.** They need second-order response
  (Z-vector on top of U^x). The semi-numerical route stays their path.
- **Storing ERI second derivatives.** They are contracted on the fly; the
  9N² result is the only output.
- **Starting the Hessian from DFT**, although it is what users run. It adds
  the XC second derivatives, f_xc in the response (the analytic f_xc
  product exists, `docs/KS_STABILITY.md`) and grid-weight derivatives. It
  follows once RHF proves the route. KS shares only the response machinery
  of part A.

## Not in this scope

- UHF Hessian (the UHF `OrbitalHessian` exists and batches already; it is
  the next scope after RHF), RKS/UKS Hessians, PCM, ROHF.
- Analytic dipole and polarizability derivatives. Once U^x exists they come
  almost free, as a follow-up to `docs/IR_RAMAN_SPECTRA.md`.
