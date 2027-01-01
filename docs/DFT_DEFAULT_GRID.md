# Should `planck-dft` change its default grid policy, and to what?

**Yes. The default is `pyscf-nwchem-2.13@fine`**, PySCF's own grid at level
5, replacing `legacy@normal` (switched 2026-11-29, `src/base/types.h`). It is
the only setting that meets the default accuracy tier on every fixture with
margin, at about twice the cost in a small basis and 1.15× in cc-pVTZ.
`pyscf-nwchem-2.13@ultrafine` is the tight preset.

Related answers: pruning qualification in `docs/DFT_GRID_CONVERGENCE.md`,
gradient cost in `docs/DFT_XC_GRADIENT_PERFORMANCE.md`. Open items live in
`vault/Status/Open Work.md` item 13, together with the meta-GGA V5 rule.

## The settings

| Role | Setting | Gradient orientation noise | Cost vs `legacy@normal` |
|---|---|---:|---:|
| default | `pyscf-nwchem-2.13@fine` | ≤ 3.1e-6 Ha/Bohr (≥ 9× margin); frequencies ≤ 0.28 cm⁻¹ | 1.8–2.1× (6-31G\*), 1.15× (cc-pVTZ) |
| tight (opt-in) | `pyscf-nwchem-2.13@ultrafine` | ≤ 8.2e-7 Ha/Bohr, naphthalene included | ~2× the default |
| previous default | `legacy@normal` | 4–13e-4 Ha/Bohr | 1 |

- `grid` maps to PySCF levels 1/3/5/7 (coarse/normal/fine/ultrafine).
- `pyscf-nwchem-2.13` is PySCF 2.13 `_default_ang` + `nwchem_prune` without
  the light-atom reduction (`grid.h`, `resolve_grid_spec`).
- The old default still runs with both `grid normal` and
  `grid_policy legacy`.
- `grid_angular_points` bypasses the pruning policy, and the radial table
  does not depend on the policy, so inputs that set an angular count are
  unaffected by the choice.
- The tight preset has no user-facing name yet.
- UKS double-hybrid gradients still require V4 (`g4-3-v4`, 135 radial
  shells) until they are re-qualified on `@ultrafine`.

## The requirement

`legacy@normal` gradients depend on molecular orientation by 4–13e-4
Ha/Bohr. That is above the default geometry-optimization force threshold
(3e-4), so default-settings geometries and frequencies carried grid noise the
user could not see. The noise only has to be small against what the
optimizer resolves:

| Tier | Gradient orientation noise | For |
|---|---:|---|
| default | ≤ 3e-5 Ha/Bohr (1/10 of the default `geomopt_grad_tol`, 3e-4) | every geometry and frequency run |
| tight (opt-in preset; DH gate) | ≤ 1.5e-6 Ha/Bohr (1/10 of `gau_tight`, 1.5e-5) | DH gradients, tight optimizations, PySCF-matched gates |

The default tier also needs:
- frequency noise ≤ 1 cm⁻¹;
- a cost of about 2× `legacy@normal` or less at water12 6-31G\*;
- headroom, not a bare pass: the fixtures are small, and noise grows with
  system size (benzene → naphthalene doubles it).

The problem went unseen because `legacy` had been measured only at elevated
presets, as a comparison column on the UKS DH fixtures. Of the 31 DFT
derivative regression inputs, 20 override `grid_angular_points`, bypassing
pruning; 2 use V4; and none rotates its input.

## Planck and PySCF share the default grid

At the same level, Planck's default grid is PySCF's point for point. On water
B3LYP/6-31G `@fine`, both give 90058 points (PySCF pads to a multiple of 8)
and −76.3780473762 Eh.

So every DFT regression pin on the default policy is a PySCF value, taken
from `tests/pyscf/default_grid_references.py` on Planck's GBS and CODATA
2018 Bohr. The script covers 34 cases and 66 values:
- energies, with PT2 for double hybrids and C-PCM where used;
- TDDFT and TDA roots;
- KS stability eigenvalues and follows;
- Connolly ESP charges. PySCF has no ESP fit, so Planck's point generator
  and fit are ported to numpy and evaluated on PySCF's density.

Planck equals every reference at the case's own tolerance. Every printed
line agrees to its last digit except one cc-pVTZ follow energy, which
differs by 1e-10.

## Evidence

Driver for all measurements: `tests/dft_grid_orientation_audit.py`.
- It runs the input orientation plus three rigid rotations, rotates
  gradients back (or compares frequencies directly), and reports the max
  over components and rotations.
- It also records grid points, mean wall time and peak footprint.
- Raw rows: `tests/benchmarks/dft/grid_orientation/*.{json,log}`.

Settings compared, besides the two `pyscf-nwchem-2.13` levels:
- `legacy-unpruned-max` puts the scheme's largest region on every shell:
  302 for second-row atoms at `normal`, 434 at `fine`.
- V4 (`g4-3-v4`) runs at its qualified 135 radial shells.

### Gradient orientation noise

6-31G\*, Cartesian, 8 threads. max|Δg| in Ha/Bohr. ✗ fails the default
tier; **bold** meets the tight tier. "pts" is the point count relative to
`legacy@normal`.

| Setting | H2O2 PBE | H2O2 B3LYP | H2O2 HSE06 | H2O2⁺ UKS PBE | water dimer | water4 (3 Å) | benzene | naphthalene | pts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `legacy@normal` | 5.5e-4 ✗ | 4.5e-4 ✗ | 5.0e-4 ✗ | 4.4e-4 ✗ | 1.2e-3 ✗ | 1.3e-3 ✗ | 4.9e-4 ✗ | 6.6e-4 ✗ | 1 |
| `legacy@fine` | 2.7e-4 ✗ | | | | | 8.3e-5 ✗ | | | 2.2 |
| `legacy@ultrafine` | 1.4e-5 | 1.4e-5 | 1.2e-5 | 1.1e-5 | 1.5e-5 | 1.0e-5 | 2.8e-5 | | 4.2 |
| `legacy-unpruned-max@normal` | 1.1e-5 | 1.2e-5 | 1.3e-5 | 8.5e-6 | 1.5e-5 | 1.0e-5 | 3.0e-5 | 3.2e-5 ✗ | 1.8 |
| `legacy-unpruned-max@fine` | 2.5e-6 | 2.4e-6 | 2.4e-6 | 3.4e-6 | 2.6e-6 | **1.4e-6** | 8.7e-6 | | 3.8 |
| `pyscf-nwchem-2.13@normal` | 1.1e-5 | 1.2e-5 | 9.4e-6 | 1.0e-5 | 5.5e-6 | 9.1e-6 | 3.0e-5 | 3.7e-5 ✗ | 1.3–1.5 |
| `pyscf-nwchem-2.13@fine` | **5.0e-7** | **3.4e-7** | **9.4e-7** | **5.2e-7** | **4.8e-7** | **2.3e-7** | 1.5e-6 | 3.1e-6 | 3.7–4.0 |
| `pyscf-nwchem-2.13@ultrafine` | | | | | | | **4.9e-7** | **8.2e-7** † | 7.6–7.8 |
| `g4-3-v4` | **2.0e-7** | **1.3e-7** | **2.3e-7** | **1.8e-7** | **8.2e-8** | **1.0e-6** | **8.4e-7** | 3.0e-6 † | 8.7–10.7 |

† 6-31G, not 6-31G\*. V4 in 6-31G\* needs ~6.5 GB and thrashed on the 8 GiB
machine, so `@ultrafine` was run in 6-31G to match. The basis barely matters
here: in 6-31G, legacy is 6.75e-4 and `pyscf-nwchem@fine` 3.28e-6, within
5 % of their 6-31G\* values.

Values at a limit, in full:
- benzene: `legacy@ultrafine` 2.816e-5, `legacy-unpruned-max@normal`
  2.961e-5, `pyscf-nwchem@normal` 2.985e-5, `pyscf-nwchem@fine` 1.528e-6.
- Energies follow the same order: `pyscf-nwchem@fine` max|ΔE| ≤ 2.7e-7 Eh
  on every fixture; V4 1.2e-6 on water4 and 5.2e-7 on naphthalene.

What the table shows:
- **Legacy fails because of its angular pruning** (below). It is 15–40×
  over the default tier on every functional.
- **The aromatics bind, not the clusters.** Every setting that passes has
  margin on water4; the cheap ones reach the limit on benzene and fail
  naphthalene.
- **`pyscf-nwchem@fine` dominates the other robust settings.**
  - Against `legacy-unpruned-max@fine` (same points): 3–17× less noise.
  - Against V4: ~2.5× fewer points, better on both water clusters, equal on
    naphthalene.
- **The tight tier needs `pyscf-nwchem@ultrafine`.**
  - V4 and `pyscf-nwchem@fine` both double from benzene to naphthalene and
    miss it there; `@ultrafine` grows 1.7× (4.9e-7 → 8.2e-7) and passes.
  - At about V4's point count, it is 3.7× quieter on naphthalene.
  - Why V4 does worse on aromatics is not measured. Its outer bands (second
    row 170 beyond 4.5 r_Bragg) are the first suspect, as on clusters.
- **`@ultrafine` does not grow with aromatic size past naphthalene.**
  - In STO-3G (the only basis anthracene fits at this level on 8 GiB):
    naphthalene 3.5e-7, anthracene 3.1e-7 (1.71 M points, 24.5 s, 4.38 GB).
    Raw rows: `s3e_sto3g.{json,log}`.
  - STO-3G understates the noise at this level (naphthalene 6-31G is
    8.2e-7, 2.3× higher), so this shows the trend, not a 6-31G pass.
  - At the same ratio, anthracene 6-31G would be ~7.3e-7, a 2× margin.

### Frequency noise

H2O2 B3LYP/6-31G\*, at one geometry optimized with V4 (135 shells,
`geomopt_grad_tol 1.5e-5`; 16 steps, final max|g| 1.35e-5, E −151.5332138122;
case `h2o2_b3lyp_opt`). At the unoptimized audit geometry, residual forces
leak into the projected Hessian and legacy frequencies move by up to
37.7 cm⁻¹. Table: max |Δν| per mode in cm⁻¹, printed to 0.01. Raw rows
`s4_h2o2_opt.{json,log}`.

| Setting | torsion 349 | 958 | 1331 | 1470 | 3706 | 3709 | points | wall/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `g4-3-v4` (control) | 0.20 | 0.02 | 0.05 | 0.04 | 0.02 | 0.03 | 322 k | 18.7 s |
| `pyscf-nwchem-2.13@fine` | 0.28 | 0.02 | 0.03 | 0.02 | 0.02 | 0.03 | 133 k | 8.0 s |
| `legacy@normal` | 61.46 | 3.99 | 11.10 | 12.12 | 3.85 | 2.66 | 35 k | 3.9 s |

- Off the torsion, V4 meets its ~0.1 cm⁻¹ control and `@fine` matches it to
  print precision.
- The torsion is 0.20 (V4) and 0.28 (`@fine`) at 2.4× different point
  counts. So it is set mostly by the leftover force and the finite-difference
  step on a soft mode, not by the grid. Both are 3.5× under the pass mark.
- `legacy@normal` moves the torsion by 61 cm⁻¹ and sits up to 13 cm⁻¹ from
  the other two: the same failure as its gradients.

### Cost

B3LYP, 8 threads, water molecules 3 Å apart. Wall time is the mean over the
four orientations; peak is the largest. Raw rows `s5b.log` and
`s5b_{631gd,ccpvtz}_{gradient,energy}.json`; the serial-build column is
from `s5.log`, `s5_*.json`.

| Case | Run | `@fine` | `legacy@normal` | ratio | ratio, serial grid build | peak `@fine` / legacy |
|---|---|---:|---:|---:|---:|---:|
| water4 6-31G\* | energy | 1.50 s | 0.83 s | 1.81× | 2.00× | 0.72 / 0.17 GB |
| water4 6-31G\* | gradient | 2.11 s | 1.00 s | 2.11× | 2.19× | 0.72 / 0.17 GB |
| water12 6-31G\* | energy | 11.64 s | 6.37 s | 1.83× | 2.14× | 2.60 / 0.60 GB |
| water12 6-31G\* | gradient | 18.02 s | 9.01 s | 2.00× | 2.38× | 2.60 / 0.60 GB |
| water4 cc-pVTZ | energy | 24.78 s | 21.54 s | 1.15× | 1.17× | 1.94 / 0.51 GB |
| water4 cc-pVTZ | gradient | 30.07 s | 26.20 s | 1.15× | 1.08× | 1.93 / 0.50 GB |

- **The ratio is a small-basis effect.** With nb = 260 (cc-pVTZ, Cartesian)
  J and K dominate, and 4× the points add ~15 %.
- **The grid build is threaded; that is what meets the cost bound.**
  - Serial, `MakeMolecularGrid` took ~7 s of the water12 `@fine` gradient
    on one thread while seven waited.
  - The Becke weights (O(natoms²) per point) now run over points in
    parallel (`src/dft/base/grid.h`, `9702a75b`). The output is identical to
    the serial build at 1 and 8 threads.
  - Water12 gradient: `@fine` 26.2 → 18.0 s, legacy 11.0 → 9.0 s.
- Everything fits in 8 GiB; a budget from water1/water2 probes predicted
  ≤ 3.3 GB.

Preset costs (gradient, 8 threads; measured before the grid build was
threaded and, for the naphthalene `@normal` rows, before AO screening, which
changes them little because naphthalene keeps 83 % of its AO entries):

| | points | wall | peak |
|---|---:|---:|---:|
| naphthalene 6-31G\* `legacy@normal` | 166,004 | 24.0 s | 1.03 GB |
| naphthalene 6-31G\* `pyscf-nwchem@normal` | 219,644 | 27.3 s | 1.35 GB |
| naphthalene 6-31G\* `pyscf-nwchem@fine` | 618,100 | 35.3 s | 3.05 GB |
| naphthalene 6-31G `pyscf-nwchem@fine` | 618,100 | 11.5 s | 2.11 GB |
| naphthalene 6-31G `pyscf-nwchem@ultrafine` | 1,266,276 | 22.9 s | 4.28 GB |
| naphthalene 6-31G V4 | 1,444,380 | 24.9 s | 4.92 GB |
| benzene 6-31G\* `pyscf-nwchem@ultrafine` | 819,972 | 8.5 s | 2.80 GB |

### Where the time and memory go

Naphthalene B3LYP/6-31G\* gradient, `pyscf-nwchem@fine`, 8 threads, under
`sample`, before AO screening (main-thread shares):

| Phase | share |
|---|---:|
| XC matrix (`assemble_xc_matrix`) | 21.4 % |
| density on the grid | 20.4 % |
| J build (fused, direct) | 20.4 % |
| K build (fused, direct) | 20.4 % |
| ERI gradient | 9.2 % |
| XC nuclear gradient | 4.3 % |
| grid build + AO evaluation | 2.6 % |

The four stored AO arrays (npts × nb × 32 B) were 91 % of the peak. Two
changes address the grid half:
- **Fixed-order XC assembly** (`b601a9e7`): `assemble_xc_matrix` is one GEMM
  per 128-point block and spin in fixed bins, so the KS SCF is
  thread-invariant.
- **Per-block AO screening** (`1920b058`).
  - AO values and gradients are stored per 128-point block, keeping only
    the AOs above 1e-12 somewhere in the block (`ScreenedAOGrid`,
    `src/dft/ao_grid.h`).
  - Density, XC matrix and XC gradient are each one template over
    `AOBlockView`. The consumers that then still took dense arrays (the
    f_xc kernels and the DH XC-II term) were ported on 2026-12-29
    (`docs/DFT_DENSE_AO_RETIREMENT.md`).
  - Water12 `legacy@fine` gradient: 48.5 s / 4.8 GB → 15.5 s / 1.37 GB,
    with printed results identical to a build without screening.
  - Checks: `planck-dft-xc-gradient-threads` (separated dimer, screened vs
    dense ≤ 5e-16, bitwise at 1–8 threads, three mutations caught), and all
    DFT regression cases.

Fraction of AO entries kept at 1e-12 (PySCF probe on the same grids):

| | as ordered | points sorted spatially |
|---|---:|---:|
| naphthalene, 618k points | 0.86 | 0.68 |
| water12, 1.08M points | 0.27 | 0.21 |

J/K (41 % on naphthalene) is the other half of the cost. It is not a grid
question and is tracked in the vault's performance list.

### Legacy's error is its angular pruning

H2O2 PBE, legacy radial counts unless noted:

| Angular grid | max\|Δg\| | max\|ΔE\| |
|---|---:|---:|
| pruned `normal` (old default) | 5.5e-4 | 9.6e-5 |
| pruned `fine` | 2.7e-4 | 3.8e-5 |
| pruned `ultrafine` | 1.4e-5 | 2.0e-6 |
| unpruned 302 | 1.1e-5 | 1.3e-6 |
| unpruned 590 | 1.3e-6 | 9.1e-8 |
| unpruned 590, 135 shells | 1.4e-6 | 9.1e-8 |

Going from 75 to 135 radial shells changes nothing.

### V4's error grows with neighbouring molecules

V4 energy, water chain, B3LYP:

| System | max\|ΔE\| |
|---|---:|
| monomer | 1.2e-9 |
| dimer (3 Å) | 5.6e-7 |
| tetramer (3 Å) | 1.2e-6 |
| tetramer (6 Å) | 8.6e-8 |

V4 sets the angular order by u = r/r_Bragg, with small outer bands (second
row 170, H 434). Its selection and blind fixtures were single small
molecules, whose outer shells hold only a decaying tail; in a cluster those
shells pass through the neighbours. Unpruned grids at 135 shells (energy,
water4 at 3 Å):

| Angular | water1 | water4 | water4 / (4 × water1) |
|---:|---:|---:|---:|
| 590 | 3.55e-8 | 6.53e-8 | 0.46 |
| 974 | 8.44e-9 | 3.69e-8 | 1.09 |

So the cluster error is V4's pruning, not the order of its valence band.
PySCF on the same grids (`tests/pyscf/becke_floor_orientation.py`) matches
Planck to three digits. `pyscf-nwchem@fine`, with larger outer bands, is
4.6× better than V4 on water4.

## Ruled out

- **V4 as the default.** The original rule was to default to V4 if legacy is
  above ~1e-6 and V4 costs under ~1.5×. It cannot be met: V4 has 9–11× the
  points. The two tiers replace it.
- **Any `normal`-level setting as the default.** `pyscf-nwchem@normal` and
  `legacy-unpruned-max@normal` pass benzene by ≤ 1 % and fail naphthalene.
- **`legacy@fine` and `legacy@ultrafine` as the default.** `fine` fails
  water4. `ultrafine` passes, but has 2.3× the points of
  `legacy-unpruned-max@normal` for no less noise.
- **`pyscf-nwchem@fine` or V4 as the tight preset.** Both are ~3e-6 on
  naphthalene. V4 costs 2.3× the points of `@fine` for 8 % less gradient
  noise, and more points than `@ultrafine` for 3.7× more.
- **More radial shells.** 75 → 135, and 200 at 590, change nothing. Angular
  pruning is the whole effect.
- **A Becke-partition error floor on clusters.** An earlier reading of the
  water4 590 → 974 decline as a floor compared cluster grids without the
  monomer. All four waters share one orientation, so their quadrature
  errors add. water4 ≈ 4 × water1 is the expectation, and 974 meets it.
- **Streaming the AO arrays.** It was planned as the memory fix. AO
  screening removed the memory wall without re-evaluating AOs every
  iteration.

## What this leaves open

Tracked in `vault/Status/Open Work.md`, item 13 (which also holds the meta-GGA
V5 rule, because the same anthracene data decides both):
- **A user-facing name for the tight preset.** An anthracene 6-31G pass, if
  wanted first, needs a machine with ≥ 12 GB (146 basis functions, ~1.7 M
  points, ~6 GB of AO blocks). The input and the audit command are in
  `tests/inputs/exploratory/dft_grid/anthracene_b3lyp_631g_ultrafine_gradient.hfinp`.
  The same run decides the V5 question below.
- **DH auto-select.** `validate_qualified_uks_dh_grid` would select the
  tight preset instead of refusing an unqualified grid. The UKS DH gradient
  must first be re-qualified on `@ultrafine`, because V4's qualification does
  not transfer.

Not needed unless a measurement asks for them:
- AO screening stage 2: port the dense consumers to blocks, sort points
  spatially (22 % fewer AO entries on water12), prescreen shells by extent.
- **A V5 pruning policy.** For GGAs nothing measured asks for it: the STO-3G
  trend says anthracene 6-31G would still pass the tight tier at
  `@ultrafine` with ~2× margin (~7.3e-7). Meta-GGAs do ask: their gradients
  failed this grid's orientation audit (benzene M06-L 4.9e-5 Ha/Bohr) and
  now require `grid ultrafine` (`docs/META_GGA_SCOPE.md` step 5). V5 is
  qualified under the `docs/DFT_GRID_CONVERGENCE.md` protocol on aromatic
  and cluster fixtures, the families where V4's pruning failed, and is
  Open Work item 13 with the tight preset.
