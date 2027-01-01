# Scope: VV10 in the response kernels

Scoped 2027-01-01. Open Work section H, item 2. Nothing here is built. When it
lands, fold it into `docs/META_GGA_SCOPE.md` ("VV10") and `docs/TDDFT.md`.

## Short answer

- **Today** TDDFT, SOSCF, stability, polarizability and Raman refuse ωB97M-V,
  B97M-V and ωB97X-V by name. Energies, gradients and frequencies run.
- **VV10 changes the response very little:** about 1 meV on singlet excitations,
  0.03 % on a polarizability, 1e-4 Ha on a stability eigenvalue. Triplets do not
  change at all. What users lack is these functionals in TDDFT, not the accuracy
  of this term.
- **The exact term is well defined and small to write:** one new kernel class of
  about 200 lines, added in one place, the operator that TDDFT, stability and the
  polarizability share. PySCF can check all of it.
- **It is expensive.** Every pair of grid points is visited in each pass. Benzene
  TDDFT would go from 2 minutes to an estimated 8 or 9.
- **SOSCF does not need it.** Its Hessian only steers the steps. Leaving VV10 out
  cannot change the converged energy.
- **Recommendation:** SOSCF first, without the term. Then the exact kernel for the
  other workflows. Leaving the term out of those and printing a notice is the
  alternative (Decision).

## How much it matters

PySCF 2.15.0, 6-31G\*, with and without the VV10 second derivative. The reference
SCF includes VV10 in both. The grids are small: these are sizes, not reference
values.

| Quantity | Change from VV10 |
|---|---|
| water ωB97M-V, four lowest singlets | +1.12, +1.01, +1.01, +1.00 meV |
| water ωB97M-V, four lowest triplets | 0.00 meV |
| water ωB97M-V, α_zz | −0.034 % |
| water B97M-V, α_zz | −0.033 % |
| water⁺ ωB97M-V (UKS), α_zz | −0.022 % |
| lowest (A + B) eigenvalue, the same three | +8.3e-5, +8.2e-5, +7.3e-5 Ha |

For comparison, TDDFT itself is typically wrong by 0.1–0.3 eV. PySCF leaves the
term out of TDDFT by default, with a warning (`TDDFT.exclude_nlc = True`), and
always leaves it out of its second-order SCF. Not measured: weakly bound dimers,
where VV10 matters most for the energy.

## The term

VV10 depends on the total density only:

    E = Σ_i w_i ρ_i [β + ½ Σ_j w_j ρ_j Φ_ij],   Φ_ij = −3 / (2 g_i g_j (g_i + g_j)),
    g_i = ω_i R² + κ_i,

with ω from ρ and |∇ρ|² and κ from ρ. `evaluate_vv10` forms, at each point i,

    F_i = Σ_j w_j ρ_j Φ,   U_i = Σ_j w_j ρ_j ∂Φ/∂κ_i,   W_i = Σ_j w_j ρ_j ∂Φ/∂ω_i.

The response needs their first change under a trial density:

    δF_i = Σ_j w_j [Φ δρ_j + ρ_j Φ_gj δg_j] + U_i δκ_i + W_i δω_i
    T_ij = w_j [Φ_gi δρ_j + ρ_j Φ_gigj δg_j],   δg_j = δκ_j + R² δω_j
    δU_i = Σ_j T_ij    + A_i δκ_i + B_i δω_i
    δW_i = Σ_j R² T_ij + B_i δκ_i + C_i δω_i

- **A, B, C** are second-derivative sums at the ground density. They are computed
  once, as are ω, κ and their first and second derivatives.
- **One pass over the pairs serves every trial vector.** Φ and its derivatives are
  shared. Each vector adds two terms to δF and two to T, because ∂/∂ω_j is R²
  times ∂/∂κ_j.
- **The result is GGA-shaped:** δv_ρ and δv_σ at each point, turned into a matrix
  as `UKSXCKernel::apply_batch` already does.
- **Spin.** δρ is the α + β sum, and both spins get the same matrix. It vanishes
  for a triplet, which skips it as it skips Coulomb. (A − B) has no VV10 term.

PySCF has the same quantities in `hessian/rks.py` (`get_vnlc_resp1`), after Liang,
Feng, Liu and Head-Gordon, J. Chem. Phys. 158, 204109 (2023).

## Where it goes

| Piece | Change |
|---|---|
| `src/dft/xc_grid.cpp` or a new `vv10_kernel.cpp` | `prepare_vv10_kernel(grid, AOs, total density, b, C)` and `apply_batch(trial densities)` |
| `UKSXCKernel::apply_batch` | its block assembly from point coefficients becomes a shared function |
| `UksOrbitalHessianInputs` | a pointer to `PreparedSystem::vv10`, null without VV10 |
| `build_uks_orbital_hessian_spin_pair_op` | adds the matrix to both spins, where Coulomb acts |
| `FUNCTIONAL_SUPPORT` | the VV10 row allows TDDFT, orbital Hessian and polarizability |
| `tests/dft_capabilities.cpp`, `water_wb97mv_vv10_rejected` | the accepted combinations; the rejection case becomes a positive one |

The functional's own f_xc needs nothing. libxc gives it without VV10, as the SCF
uses it.

**Still refused afterwards:** the analytic KS Hessian (meta-GGA and VV10 nuclear
terms, section D) and PCM response. Raman with VV10 works through the
semi-numerical Hessian, which needs only the polarizability.

## Cost

Measured on water / 6-31G\*, default grid, 4 threads: an SCF iteration takes 0.28 s
with ωB97M-V and 0.015 s with M06-2X. So one VV10 pass is about 0.26 s, for 29,339
points above the density threshold.

| | Points above 1e-8 | Pairs | One SCF pass |
|---|---|---|---|
| water | 29,339 | 8.6e8 | 0.26 s (measured) |
| benzene | 128,586 | 1.7e10 | ~5 s (scaled) |

A response pass also does work for every vector. At a guessed 0.12 ns per pair and
vector, a benzene pass with 18 vectors is about 45 s, so 9 passes add 6 to 7
minutes to a 134 s solve. Measure this in step 2 before optimizing.

**If it is too slow,** a coarser VV10 grid for the response alone is the first thing
to try. The term is about 1 meV, so a 1 % error in it does not matter, and cost
falls with the square of the points. It would stop matching PySCF's default grid,
so it needs its own measured error.

**Parallel.** Outer points are independent, as in `evaluate_vv10`: threads share
them with no reduction. Under MPI each rank takes a slice and the per-point results
are summed. Unlike f_xc, this term is worth splitting.

## Steps

**1. SOSCF without the term**
- Allow SOSCF for VV10 functionals. The gradient keeps VV10 through the Fock
  matrix. Log that the Hessian leaves it out.
- `FUNCTIONAL_SUPPORT` has one column for SOSCF and stability. Split it, because
  stability must wait for step 3.
- Gate: water and water⁺ ωB97M-V with SOSCF reach the DIIS energy to 1e-9 Eh. Record
  the iteration count beside ωB97X's, to see what the missing term costs.

**2. The kernel**
- Unit test: `apply_batch` against a central difference of Planck's own VV10
  matrix (`evaluate_vv10` and `assemble_xc_matrix`), on water and on a C1
  molecule, for a random symmetric trial density. Also linearity, symmetry of
  the bilinear form, and the same result at 1 and 4 threads.
- Compare one product with PySCF's `get_vnlc_resp1` on the same grid and density.
- Time one pass against the number of vectors.

**3. Wire it and lift the refusals**

| Case | Reference |
|---|---|
| water ωB97M-V TDDFT singlets, Casida | PySCF with `exclude_nlc = False` |
| the same, triplets | PySCF; also equal to a run without the term |
| water ωB97X-V TDA (GGA-based) | PySCF |
| water⁺ ωB97M-V TDDFT, UKS, spherical | PySCF |
| water B97M-V polarizability | PySCF CPKS with `gen_response(with_nlc=True)` |
| H2O2 (C1) ωB97M-V polarizability | finite field of Planck's own dipole, which needs no response code |
| water ωB97M-V stability, both channels | PySCF `gen_response` eigenvalues |
| TDDFT at 1 and 4 threads, and at 2 and 3 ranks | each other |

- Mutation: dropping the term must fail the singlet cases and leave the triplets
  passing. It is worth about 4e-5 Ha, so the tolerance must be 1e-6 Ha or tighter.

**4. Docs:** the VV10 rows of `META_GGA_SCOPE.md`, `TDDFT.md` and `CAPABILITIES.md`.

## Decision

Which treatment for TDDFT, stability and polarizability?

| | Exact kernel (recommended) | Leave it out, with a notice |
|---|---|---|
| Work | ~200 lines, ~9 cases | ~20 lines, ~4 cases |
| Error | none | ~1 meV, 0.03 % |
| Cost at run time | large for big molecules | none |
| Agrees with PySCF | with `exclude_nlc = False` | with PySCF's default |

The exact kernel is recommended because Planck otherwise either computes a term or
refuses by name, and a stability eigenvalue near zero can change sign by 1e-4 Ha.
The second option is reasonable if the aim is only to make the functionals usable
in TDDFT soon, and it can come first: step 3 replaces it with no other change.

## Risks

| Risk | Answer |
|---|---|
| Points where ∇ρ = 0, where dω/dσ is singular | `evaluate_vv10` already treats them; the second derivatives need the same care, and a test at a nucleus-centred point |
| The set of points above the density threshold | fix it from the ground density, as PySCF does |
| The term is smaller than the test tolerance | the mutation check above |
