# How should Planck compute Raman (and IR) spectra?

Scope, opened 2026-11-29. Nothing here is built. It expires when the work
lands; rewrite it then as the answer. Status lives in `vault/Status/`.

## The proposal

**Semi-numerical: an analytic static polarizability (CPHF/CPKS, three
solves) at every displaced geometry of the existing Hessian loop, finite
differenced into ∂α/∂x, then projected onto the normal modes.** IR
intensities come along on the same loop, from the dipole at each
displacement, and land first because they need no new response code.

This reuses everything `docs/FREQUENCY_COST.md` built: one routine visits
every displacement, starts each from the reference density, displaces only
symmetry-unique atoms, and splits displacements across MPI ranks. The loop
gains a per-displacement property vector (μ: 3, α: 6) beside the gradient.

## What exists and what does not

| Piece | State |
|---|---|
| Dipole integrals and moments, Cartesian and spherical | exist (`src/populations/multipole.h`) |
| HF orbital Hessian A + B, matrix-free, RHF and UHF | exists (`Correlation::OrbitalHessian`; the GMRES Z-vector solver `solve_rhf_cphf` takes one RHS) |
| KS A + B with analytic f_xc (LDA, GGA, global and range-separated hybrids) | exists as the UKS SOSCF / stability operator (`docs/KS_STABILITY.md`); RKS is the UKS operator at C_α = C_β |
| Displacement loop with symmetry fill and MPI stripe | exists (`src/freq/hessian.cpp`), gradient only |
| Electric-field term in H_core (finite-field oracle) | missing |
| Polarizability, dipole derivatives, IR intensities, Raman activities | missing; nothing in `src/` mentions them |
| Reference values | `pyscf-properties` 0.1.0 installed in `tests/pyscf/.venv` (2026-11-29): `pyscf.prop.polarizability` for RHF/UHF/RKS/UKS static α (RHF water/6-31G matches finite field to 1.9e-5 at h = 1e-3; the module warns "under testing", so keep the finite-field gate too). It has no IR or Raman intensities (`pyscf.prop.freq` is frequencies only), so those references are finite differences of PySCF dipoles and α |

## Cost

Per displacement: the SCF (~14 Fock builds, measured), the gradient, and
three CPHF solves (~10–15 operator actions each, estimated, one Fock build
per action). That is roughly 3–4× a plain frequency run. The three dipole
right-hand sides are the natural first user of the multi-density Fock build
in `docs/ANALYTIC_HESSIAN_SCOPE.md` step 7: batched, they cost about one
SCF's worth, and Raman falls to ~1.5× a frequency run. Measure before
claiming either.

## Steps

1. **Finite-field term.** An `electric_field Fx Fy Fz` keyword (a.u.)
   adding F·r to the electronic H_core and −F·Σ Z_A R_A to the nuclear
   energy, applied in the one place every H_core passes through (find it;
   do not patch each caller). It is a feature in its own right and the
   oracle for steps 2–3. Gate: −dE/dF by central differences equals the
   printed analytic dipole (RHF, UHF, RKS, UKS).
2. **Static polarizability, HF.** α_kl = −4 Σ_ai μ^k_ai U^l_ai (RHF; the
   UHF sum over spins without the 2), with A U^l = −μ^l_vo, through
   `OrbitalHessian`. Print the tensor, the isotropic value and the
   anisotropy, and write them to the results JSON. Gates: Planck
   finite-field second differences of the energy (step 1) and PySCF
   finite-field, water and C1 H2O2, Cartesian and spherical.
3. **Static polarizability, KS.** The same solve with the KS A + B. Gates
   as step 2, for an LDA, a GGA, B3LYP and a range-separated hybrid. Under
   RI-JK it uses the fitted operator (as SOSCF does).
4. **IR intensities.** The Hessian loop carries the dipole of each
   displaced SCF. ∂μ/∂x is finite differenced (atomic polar tensors),
   projected onto the normal modes, and reported in km/mol. Symmetry fill
   for a property p with p(R·x) = T_R p(x): ∂p/∂x_b = T_R (∂p/∂x_a) Rᵀ
   (T_R = R for μ). This is the Hessian's D_R relation with D_R replaced
   by T_R, so it is one generalization of the existing fill, not a second
   one. The property columns go into the same MPI allreduce. Gates: a
   PySCF reference from dipoles at the same displaced geometries; symmetry
   on vs off; MPI vs serial at every printed digit.
5. **Raman activities.** Carry α (6 components, T_R = R ⊗ R) the same way.
   Per mode: a' (mean of ∂α/∂Q), γ'² (anisotropy), the activity
   45a'² + 7γ'² in Å⁴/amu, and the depolarization ratio 3γ'²/(45a'² + 4γ'²).
   Pin the unit conversions against the published convention, cited in the
   code. Gates: PySCF finite-field α at the same displaced geometries,
   finite differenced the same way; symmetry on vs off (CH4/Td, where the
   activities have exact degeneracies); MPI vs serial.
6. **Dynamic α(ω) and cross-sections.** α at the laser frequency needs the
   full linear-response pair (A + B)(A − B) − ω². A − B is diagonal for
   pure functionals but needs K for HF and hybrids, which `OrbitalHessian`
   does not provide. Then Raman intensities with the excitation-frequency
   and Boltzmann factors. Only after static Raman is gated.

## Ruled out or deferred, with reasons

- **Fully numerical α** (finite fields at every displaced geometry): 6U × 6
  or more SCFs with a nested second difference. It is noisier and more
  expensive than CPHF. It stays only as the step-1 oracle.
- **Analytic ∂α/∂x** by the 2n+1 rule needs U^x, the CPHF response to
  nuclear coordinates, which is the analytic Hessian's own machinery
  (`docs/ANALYTIC_HESSIAN_SCOPE.md`). It follows that scope; it does not
  lead it.
- **DFT grid noise.** Finite differences of α inherit the grid's
  orientation noise, as the frequencies do. Raman on `legacy` grids
  inherits the 4–13e-4 Ha/Bohr gradient noise. Gate DFT Raman on
  `pyscf-nwchem-2.13@fine` (`docs/DFT_DEFAULT_GRID_SCOPE.md`).

## Not in this scope

- PCM (needs the PCM response term in the CPHF operator), ROHF, MP2/CC
  polarizabilities, double hybrids. Each is refused by name.
- Resonance Raman, ROA, hyper-Raman, and vibronic or anharmonic effects.
