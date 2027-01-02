# How does Planck compute IR and Raman spectra?

## Answer

**Every HF and KS frequency run prints IR intensities. `raman .true.` adds
Raman activities and depolarization ratios, and `laser_wavelength` takes α
at the laser frequency and adds Stokes cross-sections.** This covers RHF,
UHF, RKS and UKS, Cartesian and spherical, with symmetry and under MPI.

Every value is a double-harmonic analysis of quantities differenced over
the semi-numerical Hessian's own displacements: the analytic dipole and the
analytic (CPHF/CPKS) polarizability at each displaced geometry. That
analysis, built from PySCF gradients, dipoles and polarizabilities at the
same geometries, agrees with Planck to ≤ 5.2e-5 km/mol (IR, 4e-7 relative)
and ≤ 1.4e-5 Å⁴/amu (Raman). Serial and MPI runs agree bitwise. The dynamic
α(ω) equals `pyscf-properties` `polarizability_with_freq` to 1e-8 for HF and
for pure, global-hybrid, range-separated and RI-JK functionals.

The work came in six steps, and code comments and tests cite them by number:

1. A finite electric field in H_core, the oracle for everything after it.
2. The static α for HF (CPHF).
3. The static α for KS (CPKS).
4. IR intensities from the dipole carried through the Hessian loop.
5. Raman activities from α carried through the same loop.
6. The dynamic α(ω) and the Raman cross-sections.

**Not covered:**

- IR for correlated gradients (MP2, double hybrids). Their dipole is the
  relaxed correlated one, so those runs print no intensities and say why.
- Raman for PCM, correlated methods or double hybrids, each refused by
  name. (ROHF Raman runs, static and dynamic, on the semi-numerical Hessian:
  `docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md` Part A.)
- Resonance Raman, because a laser above the first excitation needs damped,
  complex-ω response.

## 1. Finite electric field

`electric_field Fx Fy Fz` in `%begin_geom` (a.u., input frame) is stored on
`Molecule::_electric_field`. `_compute_potential`, the one call every H_core
build makes, adds Σ F_k ⟨μ|r_k|ν⟩. `_compute_nuclear_repulsion` adds
−F·Σ Z_A R_A. Both use the coordinate origin of the printed dipole, so
E(F) = E(0) − μ·F − ½F·α·F holds for ions too. SAD atoms build a fresh
`Molecule`, so the guess never sees the field.

A field switches symmetry off through `Molecule::symmetry_blocker()`. That
is the one rule both drivers apply; ghost atoms are the other reason it
blocks symmetry. `validate_request_support` (`src/scf/capabilities.cpp`) refuses a field in three
cases:

- with any workflow other than a single point (there is no field nuclear
  gradient),
- with `guess full`, which would reuse the checkpoint's H_core,
- with counterpoise.

Gate (`tests/finite_field_dipole_compare.py`, core): −dE/dF at h = 1e-4
equals the analytic dipole to ≤ 2.5e-8 a.u. on four cases:

- C1 H2O2, RHF, spherical 6-31G\*;
- C1 H2O2, RKS/B3LYP;
- the charged, off-symmetric water cation, UHF;
- the same cation, UKS/PBE.

The charged cases pin the origin, because a mismatch would show as
charge × offset. As an independent check, the field shifts the UHF
water-cation energy identically in PySCF, to 1.2e-11 Eh. That check also
showed an 8.4e-9 Eh offset at zero field, which came from PySCF's built-in
6-31G and Bohr. The reference script uses Planck's GBS and CODATA 2018 Bohr
and agrees to 1e-12.

## 2–3. Static polarizability (HF and KS)

`polarizability .true.` in `%begin_control` works in both binaries. It
prints the tensor (in the SCF frame), the isotropic mean and the anisotropy,
and writes `polarizability_au` to the results JSON.

One assembly, `Properties::polarizability_from_response`
(`src/populations/polarizability.cpp`), takes a spin-resolved response
solver. With A U^l = −(D_l)_vo:

```
α_kl = −2 Σ_σ Σ_ai (D_k^σ)_ai U^{l,σ}_ai
```

A restricted reference passes equal spins. The field is a singlet
perturbation, so U^α = U^β, which gives the RHF factor −4.

- **HF (step 2):** `compute_scf_polarizability` passes `solve_rhf_cphf` /
  `solve_uhf_cphf`, the SCF's own `OrbitalHessian`. RI-JK runs use the
  fitted operator.
- **KS (step 3):** `compute_ks_polarizability` (`src/dft/driver.cpp`)
  passes GMRES on the spin-conserving KS (A + B). That operator follows the
  HF orbital Hessian's convention, so A U = −(D_l)_vo holds unchanged. RKS
  solves the stacked α/β system with equal right-hand sides. Since
  2027-01-01 its action builds α only and repeats it (`docs/TDDFT.md`).
  - The operator comes from `build_spin_conserving_ks_hessian`, which is
    also the one construction behind RKS and UKS stability (before, each
    had its own copy). For RKS it owns the polarized libxc handles behind
    stable pointers.
  - All 35 stability and polarizability cases passed unchanged after that
    refactor.
- **Refused:** PCM, double hybrids (they need the PT2 response) and runs
  that are not single points. ROHF has its own route on its orbital Hessian
  (`rohf_polarizability`), static and, since 2026-12-28, dynamic
  (`docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md` Part B).

Gates (core):

- Every component equals the central difference of the analytic dipole at
  h = 1e-3.
  - HF: ≤ 4.4e-5 a.u. (RHF spherical, UHF).
  - KS on the `fine` grid: ≤ 5.5e-5 a.u. on RKS LDA (Slater + VWN5) and
    B3LYP, UKS PBE and CAM-B3LYP (Cartesian), and RKS B3LYP and UKS PBE in
    spherical 6-31G\*.
  - Halving h cuts the B3LYP residual by exactly 4×, which makes it pure
    h² truncation.
  - The gate differences the analytic dipole rather than taking a second
    difference of the energy. A first difference is about 100× more
    accurate at the same step.
- Every element equals `pyscf-properties` 0.1.0 to the 8 printed decimals
  (`tests/pyscf/polarizability_references.py`), pinned through the
  isotropic value and the anisotropy at 1e-7. KS uses the same unpruned
  150 × 590 grid as the reference. On `fine` the gap is 4e-6–6e-5, all of
  it from the grid.

The spherical KS fixtures use 6-31G\*, because 6-31G has no d shells and its
spherical and Cartesian sets are the same. In 6-31G\* the KS operator lifts
the working-basis MOs to Cartesian once. The spherical result differs
visibly from the Cartesian one (B3LYP isotropic 10.03506 vs 10.20898), which
shows the gate exercises the lift rather than bypassing it.

## 4–5. IR and Raman from the Hessian loop

**One displacement loop carries a property vector.** The semi-numerical
Hessian (`src/freq/hessian.cpp`) visits every displacement of the
symmetry-unique atoms, warm-started from the reference density and split
over MPI ranks (`docs/FREQUENCY_COST.md`). Its runner returns
`{gradient, properties}` from the same SCF:

- the dipole μ (3 components);
- with `raman`, also α as (xx, xy, xz, yy, yz, zz) (6 components).

The HF runner computes them after `Opt::run_scf_gradient`. The KS runner
computes them inside `run_analytic_gradient_current_geometry`, where the
CPKS operator's grid and AO values live. The property columns dp/dx are
central differences, like the Hessian's, and ride the same allreduce. A rank
that ran no displacement learns the vector length from the reduce.

**Symmetry fill.** For an atom b = R(a), the Hessian columns come from
H[:, b] = D_R H[:, a] Rᵀ. Properties obey the same relation with D_R
replaced by T_R:

```
dp/dx_b = T_R (dp/dx_a) Rᵀ
```

Here T_R = R for μ, and for α it is α → R α Rᵀ written as a 6 × 6 map. CH4
in Td displaces 2 of its 5 atoms (12 gradients instead of 30) and
reproduces the symmetry-off values.

**Intensities** (`Freq::vibrational_intensities`). L holds the orthonormal
eigenvectors of the mass-weighted Hessian, and the property derivative
along mode k is dp/dQ_k = Σ_j dp/dx_j L_jk/√m_j.

- **IR (step 4):** A_k = N_A e² / (12 ε₀ c² amu) |dμ/dQ_k|².
  - The constant is 974.88 km/mol per e²/amu from CODATA 2018. This is the
    customary 42.2561 km/mol per (D/Å)²/amu, using 1 e·a₀/a₀ = 4.8032 D/Å.
  - Source: Wilson, Decius & Cross (1955), ch. 7.
- **Raman (step 5):** Long, The Raman Effect (2002), §5.5.
  - Mean polarizability derivative: a' = tr(α')/3.
  - Anisotropy: γ'² = ½[(α'xx−α'yy)² + (α'yy−α'zz)² + (α'zz−α'xx)² +
    6(α'xy² + α'xz² + α'yz²)].
  - Activity: 45a'² + 7γ'² in Å⁴/amu.
  - Depolarization ratio: ρ = 3γ'²/(45a'² + 4γ'²).

**Output.** A "Vibrational Spectrum" table follows the frequencies. Its
"Spectrum Mode N :" rows give the frequency and the IR intensity, and with
`raman` also the activity and ρ. The results JSON gets
`ir_intensities_km_mol`, `raman_activities_A4_amu` and
`depolarization_ratios`.

**Refused:** `raman` without `calculation frequency`
(`water_rhf_raman_energy_rejected`), and `raman` on a correlated method
(`water_rmp2_raman_freq_rejected`).

## 6. Dynamic α(ω) and cross-sections

**The response pair.** With U = (X + Y)/2 and W = (X − Y)/2, the
time-dependent response at frequency ω is

```
(A + B) U − ω W = −D_vo,     (A − B) W − ω U = 0,
```

and α(ω) assembles from U exactly as the static α does
(`polarizability_from_response` is unchanged). At ω = 0, W = 0 and the pair
reduces to the static equations. So the static path stays, and the dynamic
one is used only with `laser_wavelength` (nm, in `%begin_control`, together
with `polarizability` or `raman`; alone it is refused).
`Properties::frequency_response_solver` solves the pair by GMRES as one
symmetric system of size 2n, with the orbital gaps preconditioning both
halves.

**(A − B).** It acts on the antisymmetric density M − Mᵀ, with
M = C_v x C_oᵀ. That density has no charge density, so the Coulomb and
XC-kernel terms cancel and only exact exchange remains, per spin for RHF
and UHF alike:

```
((A − B) x)_ai = (e_a − e_i) x_ai − c_x [C_vᵀ K(M − Mᵀ) C_o]_ai
```

c_x is 1 for HF, the exchange fraction for hybrids, and 0 for pure
functionals. `OrbitalHessian::apply_pair` (HF) and
`build_uks_orbital_hessian_pair_op` (KS) apply this operator in the same
integral pass as (A + B) (`docs/FREQUENCY_CLOSURE_SCOPE.md` piece E), and
`SCF::fock_batch` builds K of the non-symmetric density M − Mᵀ (the channel
{−, −, M − Mᵀ, 1}). Two properties of that K build were checked rather than
assumed:

- The fused Fock loop accumulates K(a,c) += P(b,d)(ab|cd) per distinct
  orbit tuple and symmetrizes G only for symmetric densities, so it is
  valid for this density.
- K of an antisymmetric density is antisymmetric, so the packing must take
  the (a, i) element. The KS stability code's packer takes (i, a), which is
  harmless only for symmetric matrices.

**Cross-sections.** For each real mode below the laser wavenumber:

```
dσ/dΩ = (2π)⁴/45 (ν̃₀ − ν̃_k)⁴ · h/(8π² c ν̃_k) · S_k / (1 − e^{−hcν̃_k/kT})
```

The units are cgs, with S_k in cm⁴/g and T = 298.15 K (Polavarapu, J. Phys.
Chem. 94, 8106 (1990)). The result is printed in 1e-30 cm²/sr and written as
`raman_cross_sections_1e-30_cm2_sr`. The reference computes the same
formula, so that gate checks the plumbing; the formula itself is the
published one.

**Resonance.** At 532 nm (2.33 eV) the water cation is past its first
excitation (~2 eV), and its α_yy is −0.43 in both codes, the response beyond
the pole. Its fixtures use 1064 nm instead.

## Gates

**References.** `pyscf-properties` 0.1.0 is installed in
`tests/pyscf/.venv` next to PySCF 2.15.0. It supplies
`pyscf.prop.polarizability` (static and `polarizability_with_freq`) for RHF,
UHF, RKS and UKS. The module warns that it is "under testing", which is why
the finite-field gate stays beside it. It has no IR or Raman intensities
(`pyscf.prop.freq` gives frequencies only).

So the IR and Raman references (`tests/pyscf/vibrational_spectrum_references.py`)
are finite differences of PySCF gradients, dipoles and α. They use the same
±h = 5e-3 Bohr displacements, Planck's masses, GBS and Bohr, and the same
Eckart projection:

| Case | IR, max \|Δ\| (km/mol) | Raman, max \|Δ\| (Å⁴/amu) |
|---|---|---|
| water RHF 6-31G\* | 1.4e-5 | 9e-6 |
| water⁺ UHF 6-31G\* | 1.8e-5 | 1e-6 |
| CH4 RHF 6-31G\*, Td, symmetry on | 3.6e-5 | 1.4e-5 |
| water RKS B3LYP 6-31G\*, 150 × 590 | 3.0e-5 | 1.2e-5 |
| water⁺ UKS PBE spherical 6-31G\*, 150 × 590 | 5.2e-5 | 5e-6 |

Depolarization ratios agree to ≤ 1e-6. In
`water_rhf_ir_raman_631gd_mpi_smoke`, MPI runs at 2 and 3 ranks are bitwise
equal to the serial run.

The dynamic α(ω) references come from `polarizability_with_freq`, which uses
the non-Hermitian response `gen_response(hermi=0)`:

| Case | λ | Isotropic, Planck = PySCF |
|---|---|---|
| water RHF 6-31G\* | 532 nm | 4.42677268 |
| water⁺ UHF 6-31G\* | 1064 nm | 3.34358682 (PySCF …681) |
| water RKS PBE ((A − B) diagonal) | 532 nm | 4.76308456 |
| water RKS B3LYP | 532 nm | 4.68096915 (PySCF …916) |
| water RKS B3LYP, RI-JK | 532 nm | 4.68090958 |
| water⁺ UKS CAM-B3LYP, spherical | 1064 nm | 3.41818357 |

Every tensor element agrees to ≤ 1e-8. The HF Raman run at 532 nm
(`water_rhf_raman_532nm_631gd`) reproduces the reference activities to 1e-5
and the cross-sections to every printed digit.

**Found on the way.** The symmetry map first wrote the α block into the
dipole columns of T_R (`T.block(3, k)` where `T.block(3, 3 + k)` was meant).
IR stayed right and every symmetry-off case passed. Only CH4 with symmetry
on showed the bug, as unequal triplet activities and an A1 depolarization of
0.10 where it should be 0. Keep a symmetry-on Raman gate.

## Cost

IR adds only the dipole at each displaced geometry, one contraction of the
already converged density with the dipole integrals. Raman adds three response solves per
displacement, one per field direction, at one Fock build per operator
action.

Measured on water 6-31G\*, 18 displacements, 8 threads, 2026-12-01 (HF best
of three runs, KS one run):

| Case | frequency + IR | + Raman | Ratio |
|---|---|---|---|
| RHF (`water_rhf_ir_raman_631gd`) | 0.31 s | 1.16 s | 3.7× |
| RKS B3LYP, unpruned 150 × 590 (`water_rks_b3lyp_ir_raman_631gd`) | 6.0 s | 89.1 s | 15× |

The KS ratio is the CPKS solve itself. A single-point α on that grid takes
4.45 s against 0.78 s for the SCF alone. So one α costs about 3.7 s, almost
five SCFs, because every GMRES action applies the f_xc kernel over the full
grid, and 18 of them account for ~67 s of the 83 s difference. The default
pruned grid is smaller, but that case has not been timed.

**After the block response solve** (`docs/ANALYTIC_HESSIAN.md`
steps 1–3, same machine and inputs, HF best of three):

| Case | frequency + IR | + Raman | Ratio |
|---|---|---|---|
| RHF | 0.33 s | 0.56 s | 1.7× |
| RKS B3LYP, unpruned 150 × 590 | 6.7 s | 18.8 s | 2.8× |

Three changes did this.

- The response GMRES applied the operator twice per iteration, and now
  applies it once, plus one confirming action at the end.
- The three field directions are solved together, with one integral pass
  per iteration for all of them.
- For KS, the f_xc kernel action on the grid, 98 % of the operator's time,
  now handles all directions in one grid pass and runs threaded; it was
  serial. One CPKS α on that grid fell from 4.45 s to 1.25 s.

## Ruled out or deferred, with reasons

- **Fully numerical α** (finite fields at every displaced geometry). It
  needs 6U × 6 or more SCFs with a nested second difference, and it is
  noisier and more expensive than CPHF. It stays only as the oracle in
  step 1.
- **Analytic ∂α/∂x** by the 2n+1 rule. It needs U^x, the CPHF response to
  nuclear coordinates, which is the analytic Hessian's own machinery
  (`docs/ANALYTIC_HESSIAN.md`). It follows that work rather than
  leading it.
- **DFT grid noise.** Finite differences of α inherit the grid's
  orientation noise, as the frequencies do, and on `legacy` grids that is
  the 4–13e-4 Ha/Bohr gradient noise. The default grid has been
  `pyscf-nwchem-2.13@fine` since 2026-11-29
  (`docs/DFT_DEFAULT_GRID.md`), so DFT Raman runs need no grid
  override.
- **PCM** needs the PCM response term in the CPHF operator. (**ROHF** Raman
  runs on the semi-numerical Hessian with the ROHF α, static and dynamic:
  `docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md` Part A.) **MP2/CC
  and double hybrids** need a relaxed correlated dipole and α. Each is
  refused by name.
- **Resonance Raman, ROA, hyper-Raman, and vibronic or anharmonic effects**
  are not covered.
