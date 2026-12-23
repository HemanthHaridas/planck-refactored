# How does Planck add Grimme's D4 dispersion correction?

Answered 2026-12-04 (opened as a scope 2026-11-10). Status lives in
`vault/Status/`. D3 is answered in `docs/DISPERSION_D3.md`; D4 reuses its
whole route.

## Answer

Planck links **dftd4 v4.3.1** (LGPL-3.0-or-later), fetched by
`ExternalProject` at build time and linked statically, like simple-dftd3. No
D4 code or data is in the tree. `planck-dft` takes

```
%begin_dft
    dispersion            d4        # alongside none | d3bj | d3zero | d3bj-atm | d3zero-atm
    dispersion_functional r2scan    # optional; derived from the functional
%end_dft
```

D4 is a function of the nuclear geometry and the total charge, so it enters
exactly where D3 does: `DFT::Dispersion::compute` (`src/dft/dispersion.cpp`)
is called once per KS scaffold call (energy) and once in
`compute_analytic_ks_gradient` (gradient). The `d4` branch there is the only
new code; geometry optimization, frequencies (the analytic KS Hessian's
dispersion block included, `DFT::Dispersion::hessian`), the KS half of
double-hybrid gradients, ghost-atom handling and parameter-name derivation are
D3's, unchanged. The D4 block is not gated on its own: the D3 one is (against
pyscf-dispersion's analytical Hessian), and the two share every line but the
library call.

What D4 adds over D3:

- **Charges.** D4's C6 coefficients depend on atomic partial charges. dftd4
  computes its own electronegativity-equilibration (EEQ) charges through the
  `multicharge` library, constrained to the molecule's total charge, which
  `compute` passes in (`_molecule.charge`). Planck's SCF charges are not used;
  that is D4's design.
- **Three-body term on.** `dispersion d4` loads the rational-damping
  parameters with the ATM term (s9 = 1), as the dftd4 program and PySCF's
  `mf.disp = 'd4'` do by default. There is no `d4` without ATM.

### The build

dftd4 needs mctc-lib, multicharge and LAPACK.

- **mctc-lib: one copy.** dftd4 v4.3.1 pins mctc-lib v0.7.0, the version
  simple-dftd3 v1.7.0 already installs. `dftd4_ep` depends on `dftd3_ep` and
  finds that install through `CMAKE_PREFIX_PATH`, so only one mctc-lib is
  compiled and linked; two static copies of the same Fortran modules would be
  a link-time hazard. multicharge is fetched by dftd4 itself.
- **LAPACK: a Planck requirement.** BLAS and LAPACK are required for all of
  Planck (`find_package(BLAS/LAPACK REQUIRED)`, as ORCA requires them):
  Accelerate on macOS, OpenBLAS in CI (`libopenblas-dev`), `-DBLA_VENDOR` to
  choose. dftd4 receives the resolved `BLAS_LIBRARIES` / `LAPACK_LIBRARIES`,
  so it uses the same vendor as Eigen consumers. D4 uses LAPACK only for
  the EEQ solve, an (N+1)² system per geometry.
- **Target ownership.** `planck_dispersion` carries D3/D4 only to their four
  implementation consumers. D4 links `multicharge`, then `mctc_lib`; multicharge
  owns its LAPACK requirement. Unrelated executables no longer inherit Fortran
  runtime links. This replaces the original directory-wide settings
  ([BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md)).
- `PLANCK_WITH_DFTD4` (default on) needs `PLANCK_WITH_DFTD3` and switches off
  with it; `dispersion d4` then fails by name.

## Evidence

PySCF's D4 path (pyscf-dispersion) does not load on macOS arm64
(`docs/DISPERSION_D3.md`), so each reference is the sum of two independent
pieces (`tests/pyscf/d4_references.py`): PySCF 2.15.0 KS without dispersion
(Planck's GBS and Bohr, 150 × 590 unpruned), and the dftd4 program built
from the same release against reference (netlib) LAPACK instead of
Accelerate, given the geometry in Bohr and the input's charge.

| Case | D4 term | Total / gradient |
|---|---|---|
| `water_rks_b3lyp_d4_sto3g` | equal to all 14 printed digits | equal to every printed digit |
| `water_cation_uks_b3lyp_d4_sto3g` (charge +1) | equal to all 14 printed digits | equal to every printed digit |
| `water_dimer_rks_pbe_d4_gradient_sto3g` | equal to all 14 printed digits | gradient within 7.2e-11 Ha/Bohr |
| `water_rks_r2scan_d4_631gd` (meta-GGA) | equal to all 14 printed digits | equal to every printed digit |
| `water_dimer_rks_pbe_d4_geomopt_sto3g` | 2e-14 (8-decimal geometry) | at Planck's optimum the reference E equals E_opt and its max \|g\| is 3.73e-5, Planck's own |

- The cation's D4 term (−1.51e-4 Eh) is half the neutral's (−2.95e-4), so a
  dropped charge cannot pass.
- The dftd4 program gives identical D4 energies when built against netlib
  LAPACK and against Accelerate (water, PBE and r2SCAN), so the BLAS vendor
  does not move D4 values.
- The geomopt gate found a reporting defect shared with D3: after a geometry
  optimization `Dispersion Energy :` printed 0 (the total and the results
  JSON were right). The geomopt `Result` now carries the last SCF's
  dispersion and solvation energies; the gate checks the printed value.

## Not done

- The D4S model and EEQ-BC charges (`dftd4_new_d4s_model`; dftd4's
  `--qmodel`). Not wanted yet.
- D4 without the three-body term, and custom damping parameters. Neither is
  asked for; `dispersion_functional` covers named parameter sets.
- An independent-release reference, as D3 had (pyscf-dispersion over
  simple-dftd3 v1.0.0). The dftd4 program used is the release Planck pins;
  what it checks independently is Planck's wiring (units, charge, names,
  gradient layout), not dftd4 itself.
- HF-D4, as for HF-D3: the hook would be the same two calls in the HF driver.
