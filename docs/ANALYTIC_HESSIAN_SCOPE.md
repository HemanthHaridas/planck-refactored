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

**The analytic RHF Hessian works.** `hessian analytic` in `%begin_geom`
gives frequency runs the analytic RHF Hessian. Every element equals PySCF's
`hessian.RHF` to ≤ 7.8e-10 Ha/Bohr² on water and C1 H2O2 / 6-31G\*, where
the semi-numerical Hessian is 1e-5 off (its step error), and the frequencies
equal the semi-numerical run's to 0.07 cm⁻¹. It is the default only if it
wins in measurement (step 9). On one node it does: 12× faster on water,
4.3× on H2O2, 6.9× on 18-atom C1 cyclohexane / 6-31G (143.8 → 20.8 s, all 48
frequencies within 0.06 cm⁻¹). The rule also asks for a win at equal MPI
ranks, where the semi-numerical Hessian already spreads its displacements
and the analytic one does not yet (step 10), so the default stays
semi-numerical until then. Cartesian closed-shell RHF only for now.

| Step | Piece | State |
|---|---|---|
| **A. Block response** | | |
| 1 | Batched integral pass | built |
| 2 | Batched orbital-Hessian actions, block GMRES | built |
| 3 | Polarizability and Raman on the block solve | built |
| 4 | Batched KS J/K and f_xc actions | built |
| **B. Analytic RHF Hessian** | | |
| 5 | 1e derivative matrices and explicit 1e Hessian | built |
| 6 | Explicit ERI Hessian | built |
| 6b | Block kernel for the ERI second derivatives | built |
| 7 | Derivative Fock matrices G^x[P] | built |
| 8 | 3N CPHF on the block solve | built |
| 9 | Assembly, driver, and the measurement that decides the default | built; wins single-node (6.9× on cyclohexane), default waits on step 10 |
| 10 | Symmetry-unique columns and MPI | next; decides the default |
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
| `_compute_eri_deriv2_elem` | one Coulomb quartet, 9 × 9 over centres A, B, C (per component; the reference and the fallback) | ∂_D = −(∂_A + ∂_B + ∂_C); the 12 × 12 block is (T ⊗ I) M (T ⊗ I)ᵀ |
| `HgpDeriv2BlockKernel` (`src/integrals/hgp_deriv2_block_eri.h`) | the same for every component of a shell quartet, from one primitive pass (step 6b) | as above |
| `_compute_1e_first_derivatives` | S^x and h^x = T^x + V^x for every coordinate | from the existing first-derivative kernels |
| `_compute_1e_hessian` | Σ P h^{xy} − Σ W S^{xy} (3N × 3N) | — |
| `_compute_eri_hessian` | ¼ Σ Γ ∂²(pq|rs), Γ = 2 P_pq P_rs − c_x P_pr P_qs | — |

The two Hessian contractions are threaded over fixed bins summed in order.
`_compute_eri_hessian` uses the gradient's shell-group block traversal
(`accumulate_block_eri_gradient` in `src/gradient/two_electron_gradient.h`):
the same AO quartets, Γ permutation sum, ¼ factor and Schwarz screening, the
block kernel prepared at the first surviving component of each block, and
`_compute_eri_deriv2_elem` for any block the kernel declines.

The nuclear repulsion Hessian joins at assembly (step 9); the ECP term at
step 11.

### 6b. The block kernel for the ERI second derivatives (built)

`HgpDeriv2BlockKernel` (`src/integrals/hgp_deriv2_block_eri.h`) is the
gradient's `HgpDerivBlockKernel` one order up. A second derivative of a
Cartesian Gaussian is, on one centre,

    D_p D_q φ_e = 4ζ² φ_{e+p+q} − 2ζ(e_p + δ_pq) φ_{e+q−p}
                  − 2ζ e_q φ_{e+p−q} + e_q (e_p − δ_pq) φ_{e−p−q},

and on two centres s ≠ t

    D^s_p D^t_q = 4ζ_s ζ_t (s+p, t+q) − 2ζ_s e_{t,q} (s+p, t−q)
                  − 2ζ_t e_{s,p} (s−p, t+q) + e_{s,p} e_{t,q} (s−p, t−q).

Every term is a monomial of degree ≤ 2 in the exponents times an integer
factor of the component. So the kernel runs:

- one VRR per primitive quartet to (L_AB+2 | L_CD+2), in lanes as the
  first-derivative kernel does;
- ten contractions of it, weights 1, 2α, 2β, 2γ, 4α², 4β², 4γ², 4αβ, 4αγ, 4βγ
  (α, β, γ the A, B, C exponents);
- 21 HRRs (`hgp_block::hrr`): per centre the quartet raised by 2 (weight ζ²),
  unshifted (ζ) and lowered by 2 (1); per centre pair the four (±1, ±1)
  quartets (ζ_sζ_t, ζ_s, ζ_t, 1). Lowered quartets below L = 0 are skipped,
  since their coefficients vanish.

`deriv2()` reads each component's 9 × 9 (A, B, C) block from those, with the
unraised component norm (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`, invariant
8). It declines only blocks with L_A + L_B > 10 (`hgp_block::kMaxL` after
the +2 raise), which then run per component.

**Gates** (`planck-hessian-terms`):

| Check | Result |
|---|---|
| block vs per-component, every component, water 6-31G\* (3025 blocks) | 2.8e-15 relative to the sweep's largest derivative, none declined |
| same, water cc-pVDZ (6084 blocks) | 5.7e-15 |
| same, water cc-pVTZ, f shells (1562 blocks, one in 41) | 2.9e-15 |
| explicit ERI Hessian through the block path vs FD of the 2e gradient | 8.4e-12 (unchanged) |
| bitwise checksum at 1, 2, 4, 8 threads | identical |

**Cost**, explicit ERI Hessian on H2O2 / 6-31G\*:

| Threads | Per component | Block kernel |
|---|---|---|
| 1 | — | 0.753 s |
| 8 | 5.68 s | 0.115 s |

That is about 50× at 8 threads and 6.5× parallel speedup from 1 to 8. The
whole production RHF gradient run on the same molecule takes 0.17 s, so the
explicit ERI Hessian now costs less than one gradient. A ratio against the
gradient's 2e pass alone needs a larger molecule; step 9's driver gives it.
A Rys variant (the G3 crossover) only if step 9 shows HGP losing on high-L
blocks.

`HESSIAN_TERMS_QUICK=1` runs only the ERI Hessian with its time and a bitwise
checksum, for timing work and the thread check.

### Remaining steps

Cartesian RHF, no ECP, no PCM, no RI until step 11. Each step has its own
oracle before anything is assembled.

7. **Derivative Fock matrices (built).** `_compute_derivative_fock`
   (`src/integrals/os.cpp`) gives G^x[P] = J^x − ½ c K^x for every
   coordinate, Cartesian AOs, fixed P. A derivative integral keeps the
   ERI's 8-fold index symmetry, so each unique quartet's 12 derivatives go
   through the batch's orbit accumulator (`channel_accumulate`, one channel
   `{P, 1, P, −½c}`) into the output of their own coordinate. The integrals
   come from the gradient's derivative block chain (`AutoDerivKernel`) on the
   same shell-group traversal, with `_compute_eri_deriv_elem` for declined
   blocks. Threaded over fixed bins, each holding all 3N outputs; the bin
   count falls (down to one) once 64 × 3N × nb² doubles pass 256 MB, a
   ceiling noted in the code.

   Gate (`planck-hessian-terms`): five-point FD of `_compute_2e_fock_direct`
   (J − ½K) at a fixed random P with the basis moved, every coordinate,
   3.8e-12 relative; the sum over atoms vanishes in each direction to
   3.5e-15. 0.032 s on H2O2 / 6-31G\* (8 threads).
8. **3N CPHF on the block solve (built).** `solve_nuclear_response`
   (`src/freq/analytic_hessian.cpp`) solves, for every coordinate at once,

       (e_a − e_i) U_ai + [G(dP_U)]_ai
           = −(F^x_ai − e_i S^x_ai) + 2 [C_vᵀ G(C_o S^x_oo C_oᵀ) C_o]_ai

   with F^x = h^x + G^x[P] (steps 5, 7), U_oo = −½ S^x_oo fixed by
   orthonormality, G = J − ½K. The left side is `OrbitalHessian::apply`: its
   G(2(D + Dᵀ)) is the response density of a vo rotation. The last term is
   the oo block's response, all coordinates in one more batched pass. All 3N
   right-hand sides go through one `gmres_batch`. The convention is PySCF's
   `hessian.rhf.solve_mo1` / `cphf.solve_withs1`: their `mo1` includes the oo
   block, and moving its response to the right gives the last term. There is
   no cheaper oracle for U^x than the assembled Hessian.
9. **Assembly, driver and the decision (built; single-node win).**
   - `analytic_rhf_hessian`: explicit 1e and ERI terms (steps 5, 6), the
     nuclear repulsion Hessian (`nuclear_repulsion_hessian`, closed form),
     and the response as PySCF's `hess_elec`, with D1^y = C U_full^y C_oᵀ:

         4 Σ F^x ∘ D1^y − 4 Σ S^x ∘ (C U^y ε_o C_oᵀ) − 2 Σ S^x_oo ∘ e1^y,
         e1^y_ij = F^y_ij + [C_oᵀ G(dP^y) C_o]_ij − ½ S^y_ij (ε_i + ε_j),

     G(dP^y) for all coordinates in one batched pass. The matrix is
     symmetrized; its asymmetry before that is logged (≤ 1e-10 Ha/Bohr² on
     the fixtures, a check on the response terms).
   - `compute_analytic_hessian` feeds the same `vibrational_analysis` as the
     semi-numerical path. `hessian analytic|numerical` in `%begin_geom`
     (default numerical) selects it in frequency and geomopt+frequency
     runs. No property derivatives, so no IR intensities (the run says so);
     `raman`, correlated methods, UHF/ROHF, spherical, RI-JK, ECP and PCM are
     refused by name.
   - Gates (`tests/pyscf/analytic_hessian_references.py`, PySCF 2.15.0
     `hessian.RHF` with Planck's GBS, CODATA 2018 Bohr, `mol.cart = True`):

     | Case | Analytic vs PySCF, max element | Semi-numerical vs PySCF |
     |---|---|---|
     | water 6-31G\* | 3.3e-10 Ha/Bohr² | 8.4e-6 |
     | C1 H2O2 6-31G\* | 7.8e-10 | 1.9e-5 |

     Frequencies equal the semi-numerical run's to 0.07 cm⁻¹ on both; with
     point-group symmetry on (water, C2v, reoriented frame) they equal the
     symmetry-off analytic run and carry the same labels. Regression cases:
     `{water,h2o2}_rhf_analytic_hessian_631gd` (a new `matrix` json check,
     every element to 5e-9), `water_rhf_analytic_hessian_631gd_symm`, and
     the refusals `water_rhf_analytic_hessian_{spherical,raman}_rejected`,
     `water_uhf_analytic_hessian_rejected`.
   - Measurement, whole frequency run (8 threads):

     | Molecule | Semi-numerical | Analytic |
     |---|---|---|
     | water 6-31G\* | 1.69 s | 0.14 s (12×) |
     | C1 H2O2 6-31G\* | 1.69 s | 0.39 s (4.3×) |
     | C1 cyclohexane 6-31G (18 atoms) | 143.8 s | 20.8 s (6.9×) |

     Cyclohexane is the `FREQUENCY_COST.md` fixture, rebuilt (a chair with a
     fixed pseudo-random distortion of up to 0.05 Å). All 48 frequencies
     agree to 0.06 cm⁻¹ and the Hessians to 1.6e-5 Ha/Bohr², the
     semi-numerical step error; the analytic one was symmetric to 1.0e-10
     before symmetrizing.

     The rule: flip the default only if analytic wins single-node **and at
     equal ranks**. It wins single-node. At equal ranks the comparison is
     not yet fair: the semi-numerical Hessian splits its displacements over
     MPI ranks, and the analytic one has no MPI split until step 10. So the
     default stays semi-numerical until step 10 lands and the equal-rank
     measurement (and the 30–40-atom molecule) is made.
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
| | ERI block kernel vs per-component, every component, water 6-31G\*, cc-pVDZ, cc-pVTZ (sampled) | ≤ 5.7e-15, none declined |
| | ERI Hessian bitwise at 1, 2, 4, 8 threads (`HESSIAN_TERMS_QUICK=1`) | identical |
| | derivative Fock matrices vs FD of J − ½K at fixed P; sum over atoms | 3.8e-12; 3.5e-15 |
| `{water,h2o2}_rhf_analytic_hessian_631gd` | assembled Hessian vs PySCF `hessian.RHF`, every element | ≤ 7.8e-10 Ha/Bohr² |
| `water_rhf_analytic_hessian_631gd_symm` and the three refusals | symmetry-on frequencies; refusals by name | pass |
| Regression cases on the batched operators | 74 spectroscopy, polarizability, MP2-gradient, MP2 geometry/frequency and SOSCF cases; 65 KS polarizability, Raman, TDDFT, KS stability and KS SOSCF cases | all pass |

The block-kernel sweep, the FD comparisons and the thread checksum are all in
`planck-hessian-terms`. Each finite-difference gate was checked against a
deliberate error: dropping
the cross terms from the nuclear CC block fails the 1e check at relative
error 31; giving the ERI cross-centre shift the wrong exponent keeps
symmetry and invariance but fails the ERI check at relative error 13. Using −c instead of −½c for exchange in the derivative Fock matrices keeps
translational invariance but fails their FD check at relative error 0.35.
`planck-hessian-terms` takes about 4 minutes, almost all in the serial
per-component references (the block sweep and the FD oracle), and prints
the ERI Hessian's own time. It links the Boys library (`require_boys_library`), as every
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
