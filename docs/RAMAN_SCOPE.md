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

1. **Finite-field term. Done 2026-11-29.** `electric_field Fx Fy Fz` in
   `%begin_geom` (a.u., input frame) is stored on `Molecule::_electric_field`.
   `_compute_potential`, the one call every H_core build makes, adds
   Σ F_k ⟨μ|r_k|ν⟩. `_compute_nuclear_repulsion` adds −F·Σ Z_A R_A. Both
   are about the coordinate origin the printed dipole uses, so
   E(F) = E(0) − μ·F − ½F·α·F for ions too. SAD atoms build a fresh
   `Molecule`, so the guess never sees the field. A field switches symmetry
   off through `Molecule::symmetry_blocker()`, now the one rule both drivers
   apply (ghost atoms were the other reason, previously duplicated per
   driver). `validate_requested_methods` refuses a field with any
   non-single-point workflow (no field nuclear gradient yet), `guess full`
   (it would reuse the checkpoint's H_core) and counterpoise. Gates
   (`tests/finite_field_dipole_compare.py`, core): −dE/dF at h = 1e-4
   equals the analytic dipole to ≤ 2.5e-8 a.u. on C1 H2O2 RHF (spherical
   6-31G\*) and RKS/B3LYP, and on the charged, off-symmetric water cation
   UHF and UKS/PBE. Independently, the field shifts the UHF water-cation
   energy identically in PySCF (to 1.2e-11 Eh beyond an 8.4e-9 zero-field
   basis offset).
2. **Static polarizability, HF. Done 2026-11-29.** `polarizability .true.`
   in `%begin_control` (`Properties::compute_scf_polarizability`,
   `src/populations/polarizability.cpp`). Three CPHF solves through
   `solve_rhf_cphf` / `solve_uhf_cphf`, the SCF's own `OrbitalHessian`, so
   RI-JK runs use the fitted operator. With A U^l = −(D_l)_vo:
   α_kl = −4 Σ_ai (D_k)_ai U^l_ai (RHF), −2 Σ_σ Σ_ai (D_k^σ)_ai U^{l,σ}_ai
   (UHF). It prints the tensor (SCF frame), the isotropic mean and the
   anisotropy, and writes `polarizability_au` to the results JSON. It is
   refused for DFT (step 3), ROHF, PCM and non-single-point runs. Gates:
   every component equals central differences of the analytic dipole at
   h = 1e-3 to ≤ 4.4e-5 a.u. (the γh² truncation), on C1 H2O2 RHF
   (spherical 6-31G\*) and the charged water cation UHF. Every element
   equals `pyscf-properties` to the 8 printed decimals
   (`tests/pyscf/polarizability_references.py`; pinned through the
   isotropic value and the anisotropy at 1e-7). The finite-field gate
   compares against dipole differences, not energy second differences: a
   first difference, about 100× more accurate at the same step.
3. **Static polarizability, KS. Done 2026-11-29.** The same keyword in
   `planck-dft`. One assembly, `Properties::polarizability_from_response`,
   takes a spin-resolved response solver. The SCF path passes CPHF; the KS
   path (`compute_ks_polarizability`) passes GMRES on the spin-conserving
   KS (A + B). That operator has the HF orbital Hessian's convention, so
   A U = −(D_l)_vo holds unchanged. RKS solves the stacked α/β system with
   equal right-hand sides (U^α = U^β). The operator comes from
   `build_spin_conserving_ks_hessian`, now the one construction behind RKS
   and UKS stability as well (each had its own copy). For RKS it owns the
   polarized libxc handles behind stable pointers. RI-JK runs use the
   fitted operator. Double hybrids are refused (they need the PT2
   response). Gates: dipole finite differences at h = 1e-3 on the `fine`
   grid to ≤ 5.5e-5 a.u. for RKS LDA (Slater + VWN5) and B3LYP on C1 H2O2,
   and UKS PBE and CAM-B3LYP on the water cation. Halving h cuts the B3LYP
   residual 4.42e-5 → 1.10e-5, exactly 4×, so it is truncation, not a
   kernel error. On the same unpruned 150 × 590 grid every element equals
   `pyscf-properties` to the 8 printed decimals. On `fine` the gap is
   4e-6–6e-5, all grid.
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
