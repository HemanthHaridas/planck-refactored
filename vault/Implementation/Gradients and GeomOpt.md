---
name: Gradients and GeomOpt
description: Analytic gradient implementation, geometry optimization (L-BFGS, IC-BFGS), frequencies
type: implementation
priority: medium
include_in_claude: true
tags: [gradient, geomopt, lbfgs, hessian, frequency]
---

# Analytic Gradients and Geometry Optimization

## Analytic Gradients

`src/gradient/gradient.cpp` and `src/gradient/two_electron_gradient.h` assemble ∂E/∂R across the supported references: RHF, UHF, ROHF, RI-JK, RMP2, UMP2, RI-MP2, single-state CASSCF (exact integrals), RKS, UKS (LDA, GGA, meta-GGA on `grid ultrafine`, VV10, global and range-separated hybrids, global RKS/UKS double hybrids), C-PCM, ECP, and D3/D4 dispersion.

Components:
- One-electron gradient: ∂H_core/∂R (kinetic, nuclear attraction, and ECP derivatives)
- Two-electron gradient: ∂ERI/∂R via the shared loop in `src/gradient/two_electron_gradient.h` (block derivative chain for `Auto`, per-component dispatch otherwise) or fitted 3c/2c derivatives under RI-JK / RI-MP2
- Nuclear repulsion gradient: ∂V_nn/∂R
- Orbital response (Pulay terms): couples density matrix response to basis function derivatives
- Method/environment terms: XC grid + Becke-weight / τ / VV10 terms (`src/dft/dft_gradient.cpp`), C-PCM cavity + reaction-field terms (`Gradient::pcm_gradient`, `src/solvation/pcm.cpp`), and D3/D4 dispersion (`src/dft/dispersion.cpp`)

For MP2, RI-MP2, and global double hybrids: requires orbital response (Z-vector / coupled-perturbed HF or KS) to handle the response of the reference orbitals to the nuclear displacement.

### Derivative-ERI engine dispatch

`HartreeFock::Gradient::compute_eri_deriv_dispatch` (declared in `src/gradient/gradient.h`, defined in `src/gradient/gradient.cpp`, and called by the shared two-electron loop in `src/gradient/two_electron_gradient.h`) selects the derivative engine off `calc._integral._engine` and is **engine-agnostic for every kernel** (Coulomb, LongRange, ShortRange):

- `IntegralMethod::Auto` → shell-quartet block derivative chain (`auto_deriv_block_eri.h`, `hgp_deriv_block_eri.h`, `rys_deriv_block_eri.h`) in `two_electron_gradient.h`
- `IntegralMethod::HeadGordonPople` → `HeadGordonPople::_compute_eri_deriv_elem`
- everything else → `ObaraSaika::_compute_eri_deriv_elem`

The 1-electron derivative integrals (`_compute_1e_deriv_A`,
`_compute_nuclear_deriv_A_elem`, `_compute_nuclear_deriv_C_elem`) live only
in `src/integrals/os.cpp`; HGP has no separate implementation for them and
always uses OS. They are cheap relative to the 2e term, so this is not a
performance gap.

The MP2 / UMP2 gradient code in `src/post_hf/mp2_gradient.cpp` routes its
two-electron derivative contraction through `two_electron_gradient.h` (and
`HartreeFock::Gradient::compute_eri_deriv_dispatch`), so the selected engine
is honored consistently across SCF and MP2/UMP2 gradients.

### Cross-engine validation

Engine-agnostic gradient correctness is gated by five regression cases that
run the same input twice (engine os, engine hgp) and compare:

| ID | What it tests |
|---|---|
| `water_rhf_gradient_engine_os_vs_hgp` | RHF/STO-3G analytic gradient |
| `water_b3lyp_gradient_engine_os_vs_hgp` | B3LYP/STO-3G gradient (HF-like Coulomb path) |
| `water_hse06_gradient_engine_os_vs_hgp` | HSE06/STO-3G gradient — exercises the LongRange derivative dispatch |
| `water_rhf_geomopt_engine_os_vs_hgp` | RHF/STO-3G geomopt: |ΔE| ≤ 1e-8 Eh and geom RMSD ≤ 1e-5 Å |
| `water_rmp2_gradient_engine_os_vs_hgp` | RMP2/STO-3G analytic gradient — exercises the MP2 response-intermediate derivative-ERI dispatch |

Drivers: `tests/engine_gradient_compare.py` and
`tests/engine_geomopt_compare.py`. Binary (`hartree-fock` vs `planck-dft`)
is auto-selected from the presence of `%begin_dft` in the input. Per-
component tolerance on the gradient cases is 1e-7 Ha/Bohr (limited by the
8-decimal print precision of `Atom N:` lines).

## UMP2 Gradient (commit 22c0645)

`src/post_hf/mp2_gradient.{cpp,h}` — spin-resolved UMP2 gradient intermediates for canonical UHF references:
- Same-spin and opposite-spin MP2 amplitude handling
- Correlated alpha/beta density corrections
- Spin-summed energy-weighted density
- Explicit AO pair-density contributions

Wired into the gradient driver (`src/hf_driver.cpp`) so `correlation ump2` with `calculation gradient` produces the correlated nuclear gradient (Cartesian and spherical). Regression: `water_radical_cation_ump2_gradient_smoke`.

## ROHF Analytic Gradient

`compute_rohf_gradient` in `src/gradient/gradient.cpp` is structurally the UHF
gradient — identical Hellmann-Feynman + Pulay, nucleus-position V, 2e ERI, and
Vnn terms contracted over the alpha/beta densities — with a single
ROHF-specific substitution: the energy-weighted density used in the Pulay term.

The UHF energy-weighted density `W = Σ_i ε_i C_i C_iᵀ` is only correct when the
orbitals diagonalize their own spin Fock (true for UHF). ROHF orbitals
diagonalize the effective Roothaan Fock, so `Cᵀ Fα C` / `Cᵀ Fβ C` carry
non-zero off-diagonal blocks and that form is wrong. The correct ROHF density is

```
W = Pa·Fa·Pa + Pb·Fb·Pb
```

(`build_rohf_energy_weighted_density`), with `Pa`/`Pb` the alpha/beta AO
densities and `Fa`/`Fb` the converged spin Fock matrices — all four already
persisted by the ROHF SCF into `_info._scf.{alpha,beta}.{density,fock}`, so no
Fock rebuild is needed at gradient time. This is exactly PySCF's ROHF
`make_rdm1e` (`W_a + W_b`) and reduces to the RHF/UHF energy-weighted density in
the closed-shell and unrestricted limits.

No CPHF / Z-vector solve is involved: ROHF SCF is variational, so the SCF
gradient needs none — the same reason the RHF/UHF SCF gradients don't. (A
Z-vector solve only re-enters for a future ROHF-*MP2* gradient, which would need
a new three-block ROHF CPHF solver, not the RHF/UHF ones.)

Wired into the driver (`src/hf_driver.cpp`), the geomopt inner loop
(`src/opt/geomopt.cpp`), and the semi-numerical Hessian
(`src/freq/hessian.cpp`), so `scf_type rohf` with `calculation
gradient`/`geomopt`/`tsopt`/`frequency`/`geomoptfreq`/`imaginaryfollow` runs in **both**
the Cartesian and the spherical basis. The ROMP2 gradient (#273) is its own
builder on the ROHF orbital Hessian (`docs/ROHF_CORRELATION_SCOPE.md`); ROHF PCM
remains out of scope.

### Spherical ROHF (build-then-lift W)

`compute_rohf_gradient` is spherical-ready through the same `lift_ao_matrix_if_spherical`
skin the RHF/UHF gradients use — but the energy-weighted density needs one
specific ordering. `W = Pa·Fa·Pa + Pb·Fb·Pb` is built in the SCF's own
(spherical) basis from the stored `_info._scf.{alpha,beta}.{density,fock}` and
lifted **once**. It must **not** be assembled from separately-lifted factors:
the lift is `Cᵀ M C` with `C` the non-square (n_sph × n_cart) transform, so
`C·Cᵀ ≠ I` and `lift(Pa·Fa·Pa) ≠ lift(Pa)·lift(Fa)·lift(Pa)` (the two differ by
O(1e4) on a random d-shell). This mirrors exactly how the RHF/UHF paths lift
their MO-built `W` once. In Cartesian mode the lift is the identity, so
build-then-lift and lift-then-build coincide and the Cartesian gradient is
byte-identical. The geomopt / freq inner loops inherit the spherical basis
rebuild (`rebuild_basis_dependent_state`) unchanged from the RHF/UHF path.

PySCF-gated in the Cartesian basis by `oh_rohf_gradient_sto3g`,
`ch3_radical_rohf_gradient_sto3g` (low-symmetry C1 doublet — all 12 gradient
components non-zero and off-axis, matching PySCF analytic to ~8e-8),
`oh_rohf_geomopt_sto3g` (E_opt Δ ~2e-8 Eh vs PySCF `geometric_solver`), and
`oh_rohf_freq_sto3g` (OH stretch Δ ~0.07 cm⁻¹ vs a PySCF FD-of-analytic-gradient
Hessian). In the spherical basis (6-31g*, d shell on O) by
`h2o_cation_rohf_spherical_{gradient,geomopt,freq}_631gd` (water-cation doublet;
gradient ~7.8e-8 Ha/Bohr vs PySCF `cart=False` analytic, geomopt Δ ~1.3e-7 Eh,
frequencies <0.1 cm⁻¹ per mode).

## Spherical-basis gradients, geomopt, and frequencies

The Cartesian-basis derivative integral engine in `src/integrals/` is reused unchanged for the spherical basis via a transform-at-the-skin pattern:

1. SCF (and MP2/CASSCF/KS) in spherical mode stores the density `P_sph` and energy-weighted density `W_sph` in the `(2L+1)`-per-shell basis.
2. At the gradient entry point, each AO matrix is lifted back to the Cartesian basis with `M_cart = Cᵀ M_sph C`, where `C` is the block-diagonal `[n_sph × n_cart]` transform held on `Basis._cart_to_sph`. Helper: `BasisFunctions::lift_density_sph_to_cart` in `src/basis/spherical.{h,cpp}`. In Cartesian mode the lift is a no-op pass-through.
3. The Cartesian derivative kernel then contracts `P_cart` / `W_cart` against the unchanged Cartesian shell-pair derivative blocks. The output is a real-space `natoms × 3` matrix, so nothing transforms back.

The lift is exact: for any Cartesian operator `X_cart` emitted by the integral engine, `tr(M_sph · X_sph) = tr(M_cart · X_cart)`. This is the energy-invariance contract, pinned by the `planck-spherical-density-lift` unit test in `tests/spherical_density_lift.cpp` for L = 0…4.

### Geomopt + freq inner-loop geometry transition

All geometry-moving workflows — optimization (`src/opt/geomopt.cpp`), the semi-numerical Hessian (`src/freq/hessian.cpp`), DFT displaced-geometry paths (`src/dft/prepared_system.cpp`), and the post-geomopt "Final Symmetry SCF" in `src/hf_driver.cpp` — transition geometries through one entry point: `HartreeFock::SCF::move_to_geometry` (`src/scf/working_state.{h,cpp}`). It drops the SAO basis, group operations, `_eri`, and published results; carries over a density only when its provenance (basis, size, electrons, multiplicity, reference) matches; and calls `HartreeFock::SCF::rebuild_basis_dependent_state` to:

1. **Row-renormalize `_cart_to_sph`** against the new `S_cart` (the row scaling depends on the Cartesian overlap, which moves with geometry).
2. **Rebuild `_overlap = C·S·Cᵀ` and `_hcore = C·(T+V)·Cᵀ`** in the working basis (`working_nbasis()`), including ECP terms when present.

Contract test: `planck-working-state-rebuild` (`tests/working_state_rebuild.cpp`) verifies `diag(_overlap) = 1` and idempotency for both Cartesian water/STO-3G and spherical water/6-31g* (the d-shell case that catches missing normalization).

### Driver capability gate

Method/workflow/basis validation lives in `src/scf/capabilities.cpp` (for `hartree-fock`) and `src/dft/capabilities.cpp` (for `planck-dft`) and runs before the SCF. Spherical gradients, geomopt, `tsopt`, frequencies, and `geomoptfreq` are supported for RHF, UHF, ROHF, RMP2, UMP2, RI-MP2, single-state CASSCF (exact integrals), RKS, UKS, C-PCM, and ECPs (`docs/SPHERICAL_MP2_GRADIENTS.md`, `docs/SPHERICAL_DFT.md`, `docs/CASSCF_GRADIENTS_SCOPE.md`). Double-hybrid gradients remain Cartesian-only and are refused by name in spherical mode; frozen-core MP2 gradients and state-averaged/RASSCF/RI-CASSCF derivatives are also refused by name.

### Regression coverage

Positive PySCF-gated spherical cases (water/6-31g*, exercises the d-shell transform):

| ID | What it tests | PySCF tolerance |
|---|---|---|
| `water_rhf_spherical_gradient_631gd` | single-shot analytic gradient | `1e-7` Eh / Ha-Bohr |
| `water_rhf_spherical_geomopt_631gd` | IC-BFGS to convergence, post-opt symmetry SCF | `1e-7` Eh, `≤5e-4` Ha/Bohr final force, point group `C2v` |
| `water_rhf_spherical_freq_631gd` | analytic/semi-numerical Hessian, three vibrational frequencies | `1.0` cm⁻¹ per mode |
| `water_rhf_spherical_geomoptfreq_631gd` | sequenced opt+freq at the converged geometry | `1e-7` Eh, `2.0` cm⁻¹ per mode |
| `water_rmp2_spherical_freq_631gd` | spherical RMP2 frequencies via analytic MP2 gradient | PySCF-gated |

## Geometry Optimization

`src/opt/geomopt.cpp` orchestrates two optimizers:

### Cartesian L-BFGS
- Standard L-BFGS in Cartesian displacement coordinates
- History size configurable
- Simple but can be inefficient for bond angles/torsions

### IC-BFGS (Internal Coordinate BFGS)
- Builds internal coordinates: bonds, angles, dihedrals
- BFGS update in internal coordinate space
- Backtransformation from internal → Cartesian displacements
- Better convergence for molecular geometry optimization

Convergence criteria: max force < threshold AND RMS displacement < threshold (ORCA/Gaussian defaults).

The max-force threshold is `geomopt_grad_tol` in `%begin_geom` (Ha/Bohr,
default 3e-4, `Calculator::_geomopt_grad_tol`), read by both optimizers in both
binaries. Cases compared with PySCF's `gau_tight` set it to 1.5e-5: the total
energy is stationary at the minimum, but properties such as the PCM solvation
energy move linearly with the leftover geometry error (1.5e-6 Eh at 3e-4 on the
water cation, 1.9e-8 at 1.5e-5).

### Transition-State Optimization (`calculation tsopt`, #255)

`HartreeFock::Opt::run_tsopt` in `src/opt/geomopt.cpp` implements Partitioned Rational Function Optimization (P-RFO) with Bofill Hessian updates from a starting Hessian, followed by a frequency check that requires exactly one imaginary mode. Wired into both `src/hf_driver.cpp` and `src/dft/driver.cpp` for every method with an analytic gradient; PCM and constraints are refused by name. PySCF + geomeTRIC gated on HCN ⇌ HNC and the C1 vinyl-alcohol 1,3-H shift (HF and B3LYP); see `docs/IRC_SCOPE.md`.

## Frequencies (Vibrational Analysis, IR, and Raman)

### Analytic RHF and RI-JK Hessian (`src/freq/analytic_hessian.{h,cpp}`)

The default for closed-shell RHF and RHF RI-JK frequency runs (`hessian auto`):
- Explicit 1e and ERI second derivatives (ERI via `HgpDeriv2BlockKernel`, or fitted 3c/2c second derivatives under RI-JK), derivative Fock matrices, and a 3N block CPHF solve.
- Supports Cartesian and spherical bases, ECPs, point-group symmetry (solving response only for symmetry-unique atoms), and MPI.
- Computes IR intensities and both static and dynamic (laser-wavelength) Raman activities from analytic dipole and polarizability derivatives (`docs/ANALYTIC_HESSIAN.md`, `docs/RI_JK_HESSIAN.md`, `docs/ANALYTIC_PROPERTY_DERIVATIVES.md`, `docs/ANALYTIC_DYNAMIC_RAMAN.md`).
- UHF, RKS and UKS follow the same route per spin (`docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md`). ROHF has its own assembly, `analytic_rohf_hessian`: the derivative of the ROHF gradient with W = Σσ Pσ Fσ Pσ, the response on `OrbitalHessian::rohf`, and no orbital energies (`docs/ROHF_ANALYTIC_HESSIAN.md`). All of these take IR; Raman is RHF only.

### Semi-numerical Hessian (`src/freq/hessian.cpp`)

Used for correlated methods, PCM, Raman outside RHF, and whatever `analytic_hessian_refusal` names (or when `hessian numerical` is requested):
1. Displace only symmetry-unique atoms in ±x, ±y, ±z (reconstructing symmetry-equivalent columns from point-group operations; split across MPI ranks)
2. Warm-start each displaced SCF via `SCF::move_to_geometry` and compute the analytic gradient (plus dipole/polarizability for IR and Raman)
3. Finite-difference second derivative: H_ij = (g_+(δ) - g_-(δ)) / 2δ
4. Diagonalize mass-weighted Hessian → normal modes, frequencies, IR intensities, and Raman activities
5. Imaginary frequencies flagged (negative eigenvalues)

## ImaginaryFollow

`CalculationType::ImaginaryFollow` in `src/hf_driver.cpp` follows the lowest imaginary frequency mode downhill using the Hessian eigenvector (works with `hessian auto`). Supported for HF, MP2, and single-state CASSCF (not under PCM); the DFT driver refuses imaginary-mode following by name.

## Key Files

- `src/gradient/gradient.{h,cpp}` — one-electron, PCM, and reference analytic gradients + `compute_eri_deriv_dispatch`
- `src/gradient/two_electron_gradient.h` — shared two-electron gradient loop (block derivative chain + fixed-bin reduction)
- `src/post_hf/mp2_gradient.{h,cpp}` — RMP2, UMP2, and RI-MP2 relaxed densities and gradient intermediates
- `src/post_hf/rhf_response.{h,cpp}`, `src/post_hf/uhf_response.{h,cpp}` — RHF/UHF Z-vector / CPHF machinery
- `src/scf/working_state.{h,cpp}` — `SCF::move_to_geometry` and `SCF::rebuild_basis_dependent_state`
- `src/scf/capabilities.cpp`, `src/dft/capabilities.cpp` — pre-SCF capability validation
- `src/hf_driver.cpp`, `src/dft/driver.cpp`, `src/dft/ks_evaluator.cpp` — workflow drivers and gradient runners
- `src/opt/geomopt.{h,cpp}`, `src/opt/intcoords.{h,cpp}` — L-BFGS, IC-BFGS, and P-RFO (`run_tsopt`) optimizers
- `src/freq/analytic_hessian.{h,cpp}` — analytic RHF / RI-JK Hessian and analytic IR/Raman property derivatives
- `src/freq/hessian.{h,cpp}` — semi-numerical Hessian, vibrational analysis, IR, and Raman
