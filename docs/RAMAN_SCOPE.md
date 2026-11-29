# How should Planck compute Raman (and IR) spectra?

Scope, opened 2026-11-29. Steps 1–3 landed 2026-11-29; steps 4–6 are open.
It expires when the work lands; rewrite it then as the answer. Status lives
in `vault/Status/`.

## Where it stands

**The static polarizability is in place for RHF, UHF, RKS and UKS, in
Cartesian and spherical bases, and equals `pyscf-properties` to every
printed digit.** Every tensor element agrees to 8 decimals on C1 H2O2 and
the charged water cation, for HF, LDA, B3LYP, PBE and CAM-B3LYP (KS on the
same unpruned 150 × 590 grid), including RKS B3LYP and UKS PBE in
spherical 6-31G\*. It also
equals central differences of the analytic dipole in a finite field to
≤ 5.5e-5 a.u. at h = 1e-3. That residual is the γh² truncation: halving h
cuts the B3LYP residual 4.42e-5 → 1.10e-5, exactly 4×, so there is no
kernel error behind it.

The two inputs Raman needs at every displaced geometry, the dipole and α,
now both exist. What remains is carrying them through the Hessian's
displacement loop (step 4 for IR, step 5 for Raman).

| Step | State | Commit |
|---|---|---|
| 1. Finite-field term (the oracle) | done | `b2cfa825` |
| 2. Static α, HF (CPHF) | done | `863f3057` |
| 3. Static α, KS (CPKS) | done | `863f3057` |
| 4. IR intensities | open, next | |
| 5. Raman activities | open | |
| 6. Dynamic α(ω), cross-sections | open, after static Raman is gated | |

## The plan

**Semi-numerical: an analytic static polarizability (three CPHF/CPKS
solves) at every displaced geometry of the existing Hessian loop, finite
differenced into ∂α/∂x, then projected onto the normal modes.** IR
intensities come along on the same loop, from the dipole at each
displacement, and land first because they need no response code.

This reuses everything `docs/FREQUENCY_COST.md` built. One routine visits
every displacement, starts each from the reference density, displaces only
symmetry-unique atoms, and splits displacements across MPI ranks. The loop
gains a per-displacement property vector (μ: 3, α: 6) beside the gradient.

## What landed

### Finite electric field (step 1)

`electric_field Fx Fy Fz` in `%begin_geom` (a.u., input frame) is stored on
`Molecule::_electric_field`. `_compute_potential`, the one call every H_core
build makes, adds Σ F_k ⟨μ|r_k|ν⟩. `_compute_nuclear_repulsion` adds
−F·Σ Z_A R_A. Both use the coordinate origin of the printed dipole, so
E(F) = E(0) − μ·F − ½F·α·F holds for ions too. SAD atoms build a fresh
`Molecule`, so the guess never sees the field.

A field switches symmetry off through `Molecule::symmetry_blocker()`. That
is now the one rule both drivers apply; ghost atoms were the other reason,
previously duplicated per driver. `validate_requested_methods` refuses a
field with any non-single-point workflow (there is no field nuclear
gradient yet), with `guess full` (it would reuse the checkpoint's H_core)
and with counterpoise.

Gates (`tests/finite_field_dipole_compare.py`, core): −dE/dF at h = 1e-4
equals the analytic dipole to ≤ 2.5e-8 a.u. on C1 H2O2 RHF (spherical
6-31G\*) and RKS/B3LYP, and on the charged, off-symmetric water cation UHF
and UKS/PBE. The charged case pins the origin: a mismatch would show as
charge × offset. Independently, the field shifts the UHF water-cation
energy identically in PySCF, to 1.2e-11 Eh. (An 8.4e-9 Eh zero-field
offset in that first check came from PySCF's built-in 6-31G and Bohr; the
reference script uses Planck's GBS and CODATA 2018 Bohr and agrees to
1e-12.)

### Static polarizability (steps 2–3)

`polarizability .true.` in `%begin_control`, in both binaries. It prints
the tensor (SCF frame), the isotropic mean and the anisotropy, and writes
`polarizability_au` to the results JSON.

One assembly, `Properties::polarizability_from_response`
(`src/populations/polarizability.cpp`), takes a spin-resolved response
solver. With A U^l = −(D_l)_vo:

```
α_kl = −2 Σ_σ Σ_ai (D_k^σ)_ai U^{l,σ}_ai
```

A restricted reference passes equal spins (the field is a singlet
perturbation, U^α = U^β, which gives the RHF factor −4).

- **HF:** `compute_scf_polarizability` passes `solve_rhf_cphf` /
  `solve_uhf_cphf`, the SCF's own `OrbitalHessian`. RI-JK runs use the
  fitted operator.
- **KS:** `compute_ks_polarizability` (`src/dft/driver.cpp`) passes GMRES
  on the spin-conserving KS (A + B), which has the HF orbital Hessian's
  convention, so A U = −(D_l)_vo holds unchanged. RKS solves the stacked
  α/β system with equal right-hand sides. The operator comes from
  `build_spin_conserving_ks_hessian`, now the one construction behind RKS
  and UKS stability as well (each had its own copy). For RKS it owns the
  polarized libxc handles behind stable pointers. All 35 stability and
  polarizability cases pass unchanged after that refactor.
- **Refused:** ROHF, PCM, double hybrids (they need the PT2 response) and
  non-single-point runs.

Gates (core):

- Every component equals the dipole central difference at h = 1e-3: HF
  ≤ 4.4e-5 a.u. (RHF spherical, UHF), KS ≤ 5.5e-5 a.u. on the `fine` grid
  (RKS LDA Slater + VWN5 and B3LYP, UKS PBE and CAM-B3LYP, Cartesian; RKS
  B3LYP and UKS PBE in spherical 6-31G\*). The gate
  differences the analytic dipole rather than taking a second difference
  of the energy: a first difference, about 100× more accurate at the same
  step.
- Every element equals `pyscf-properties` 0.1.0 to the 8 printed decimals
  (`tests/pyscf/polarizability_references.py`), pinned through the
  isotropic value and the anisotropy at 1e-7. KS uses the same unpruned
  150 × 590 grid as the reference; on `fine` the gap is 4e-6–6e-5, all
  grid.

The spherical KS fixtures use 6-31G\* (6-31G has no d shells, so its
spherical and Cartesian sets coincide). There the KS operator lifts the
working-basis MOs to Cartesian once, and the result is visibly different
from the Cartesian one (B3LYP isotropic 10.03506 vs 10.20898), so the lift
is exercised, not bypassed.

Not gated: post-HF energies in a field (they read the same H_core).

## Remaining steps

4. **IR intensities.** The Hessian loop carries the dipole of each
   displaced SCF. ∂μ/∂x is finite differenced (atomic polar tensors),
   projected onto the normal modes, and reported in km/mol. Symmetry fill
   for a property p with p(R·x) = T_R p(x): ∂p/∂x_b = T_R (∂p/∂x_a) Rᵀ
   (T_R = R for μ). This is the Hessian's D_R relation with D_R replaced
   by T_R, so it is one generalization of the existing fill, not a second
   one. The property columns go into the same MPI allreduce. Gates: a
   PySCF reference from dipoles at the same displaced geometries; symmetry
   on vs off; MPI vs serial at every printed digit.
5. **Raman activities.** Carry α (6 components, T_R = R ⊗ R) the same way,
   from `polarizability_from_response` at each displacement. Per mode: a'
   (mean of ∂α/∂Q), γ'² (anisotropy), the activity 45a'² + 7γ'² in
   Å⁴/amu, and the depolarization ratio 3γ'²/(45a'² + 4γ'²). Pin the unit
   conversions against the published convention, cited in the code. Gates:
   `pyscf-properties` α at the same displaced geometries, finite
   differenced the same way; symmetry on vs off (CH4/Td, where the
   activities have exact degeneracies); MPI vs serial.
6. **Dynamic α(ω) and cross-sections.** α at the laser frequency needs the
   full linear-response pair (A + B)(A − B) − ω². A − B is diagonal for
   pure functionals but needs K for HF and hybrids, which `OrbitalHessian`
   does not provide. Then Raman intensities with the excitation-frequency
   and Boltzmann factors. Only after static Raman is gated.

## References

`pyscf-properties` 0.1.0 is installed in `tests/pyscf/.venv` next to PySCF
2.15.0. It supplies `pyscf.prop.polarizability` for RHF, UHF, RKS and UKS;
the module warns "under testing", which is why the finite-field gate stays
beside it. It has no IR or Raman intensities (`pyscf.prop.freq` is
frequencies only), so the step 4–5 references are finite differences of
PySCF dipoles and α at the displaced geometries.

## Cost

Per displacement: the SCF (~14 Fock builds, measured), the gradient, and
three CPHF solves (~10–15 operator actions each, estimated, one Fock build
per action). That is roughly 3–4× a plain frequency run. The three dipole
right-hand sides are the natural first user of the multi-density Fock build
in `docs/ANALYTIC_HESSIAN_SCOPE.md` step 7: batched, they cost about one
SCF's worth, and Raman falls to ~1.5× a frequency run. Neither figure is
measured yet; step 5 measures them.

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
  inherits the 4–13e-4 Ha/Bohr gradient noise. The default grid is
  `pyscf-nwchem-2.13@fine` since 2026-11-29 (`docs/DFT_DEFAULT_GRID_SCOPE.md`), so DFT Raman gates need no grid override, and their PySCF
  references use the same grid.

## Not in this scope

- PCM (needs the PCM response term in the CPHF operator), ROHF, MP2/CC
  polarizabilities, double hybrids. Each is refused by name.
- Resonance Raman, ROA, hyper-Raman, and vibronic or anharmonic effects.
