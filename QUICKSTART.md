### Quickstart

This guide takes you from a fresh clone to a converged Hartree-Fock and DFT
calculation, then gives one short recipe for each common workflow. Each recipe
names a tracked input under `tests/inputs/regression/` that runs as written.
The keyword reference is in [README.md](README.md#input-file-format), and the
full feature status is in `vault/Status/Completion.md`.

### 1. Build

Install the system dependencies first: a C++23 compiler (GCC 13 or newer),
CMake 3.24 or newer, OpenSSL, BLAS/LAPACK, and gfortran for D3/D4 dispersion.
[README.md § Installation](README.md#installation) gives the exact Ubuntu and
macOS package commands. Then:

```bash
git clone --branch devel https://github.com/HemanthHaridas/planck-refactored.git
cd planck-refactored
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target hartree-fock planck-dft chkdump --parallel 4
```

On macOS, pass the Homebrew GCC 15 compilers and `OPENSSL_ROOT_DIR`
explicitly; Apple's `g++` is Clang (see the README's macOS configure command).
The first configure downloads Eigen, libmsym, libxc, libecpint, simple-dftd3
and dftd4 at pinned versions. The first build takes a while. If the compiler
runs out of memory, lower `--parallel`.

| Binary | Runs |
|---|---|
| `build/hartree-fock` | HF (RHF/UHF/ROHF), MP2, coupled cluster, CASSCF/RASSCF, FCI, FCIQMC, gradients, geometry optimization, frequencies |
| `build/planck-dft` | Kohn-Sham DFT (RKS/UKS), TDDFT, DFT gradients, geometry optimization, frequencies |
| `build/chkdump` | Checkpoint inspection |
| `build/planck-mpi` | MPI front end; needs a separate `-DBUILD_MPI=ON` build (see `docs/HPC_MPI.md`) |

#### License

The scientific executables need your issued `license.json` at runtime. The
build does not create one. For runs from the build tree:

```bash
mkdir -p build/runtime
install -m 600 /path/to/issued/license.json build/runtime/license.json
```

An installed copy (`cmake --install build`) reads `<prefix>/license.json`
instead. See [README.md § Install](README.md#7-install-for-use-outside-the-checkout)
and `docs/LICENSE_GATE.md`.

#### Windows (WSL2)

Planck has no native Windows build. On Windows 10 or 11, run the Linux build
under WSL2 instead. In an administrator PowerShell:

```powershell
wsl --install -d Ubuntu-24.04
```

Restart if prompted, open the Ubuntu shell, and install the build dependencies:

```bash
sudo apt update
sudo apt install -y g++ gfortran cmake git libssl-dev libopenblas-openmp-dev
```

Then follow the build steps above inside the Ubuntu shell. Notes:

- Use Ubuntu 24.04 or newer. Planck needs C++23 and CMake 3.24, which are
  newer than what Ubuntu 22.04 ships.
- Clone into your Linux home directory (`~/`), not under `/mnt/c/`. Builds
  and runs on the Windows file system are many times slower.
- The license goes in `build/runtime/license.json` for build-tree runs and in
  `<prefix>/license.json` for an installed copy, as on Linux.
- WSL2 gives Linux half of the machine's memory by default. For large jobs,
  raise it in `%UserProfile%\.wslconfig`:

  ```ini
  [wsl2]
  memory=24GB
  processors=8
  ```

  then run `wsl --shutdown` and reopen the shell.
- Windows files are visible from Linux under `/mnt/c/...`, and Linux files are
  visible from Windows Explorer at `\\wsl$\Ubuntu-24.04\home\<user>`.

### 2. First calculation

Save this as `water.hfinp`:

```text
%begin_control
    basis       sto-3g
    calculation energy
    verbosity   normal
%end_control

%begin_scf
    scf_type    rhf
%end_scf

%begin_geom
    use_symm    .true.
%end_geom

%begin_coords
3
0   1
O     0.000000    0.000000     0.117176
H     0.000000    0.756950    -0.468703
H     0.000000   -0.756950    -0.468703
%end_coords
```

Run it:

```bash
OMP_NUM_THREADS=4 ./build/hartree-fock water.hfinp
```

Output (abbreviated):

```text
[INF] Point Group :                 C2v
...
[INF] SCF Converged after 11 iterations

    MO    Symmetry              Energy (Eh)
     1          A1               -20.241738
     ...
     5          B1                -0.391245  <-- HOMO
     6          A1                 0.605676  <-- LUMO

[INF] Checkpoint :                  Saved to water.hfchk
  Total Energy                        -74.9629278541    -2039.8451839681   -47039.9474319571
```

The total energy is printed in Hartree, eV and kcal/mol, followed by the
dipole and quadrupole moments. To also write the results as JSON, add
`--json water.json` after the input file. Both binaries accept it.

Everything not set in the input takes its default: Cartesian basis functions,
the Obara-Saika engine, conventional (stored-ERI) SCF, an H_core guess and
DIIS.

### 3. First DFT calculation

Add a `%begin_dft` block and run `planck-dft` on the same molecule:

```text
%begin_dft
    exchange    b3lyp
%end_dft
```

```bash
OMP_NUM_THREADS=4 ./build/planck-dft water.hfinp
```

```text
[INF] Reference :                   RKS
[INF] DFT Grid :                    Fine
[INF] Exchange :                    B3LYP
[INF] DFT Correlation :             Using B3LYP as a combined XC functional; configured correlation is ignored
...
[INF] RKS Converged :               E = -75.3123497965 Eh after 9 iterations
```

- `scf_type rhf` gives RKS and `scf_type uhf` gives UKS.
- `exchange` takes a built-in alias (`slater`, `b88`, `pbe`, `b3lyp`, `pbe0`,
  `hse06`, `b2plyp`) or any full libxc name, for example
  `hyb_gga_xc_cam_b3lyp`, `hyb_gga_xc_wb97x_v` or `mgga_x_r2scan`. A pure
  functional also needs `correlation` (default `pbe`), for example
  `mgga_c_r2scan` with `mgga_x_r2scan`.
- The default grid is `fine`, which is PySCF's level-5 grid point for point.
  The presets are `coarse`, `normal`, `fine` and `ultrafine`.
- Meta-GGA gradients, geometry optimizations and frequencies run only on
  `grid ultrafine`. Other grids are refused with a message.

### 4. Input structure

An input is a set of `%begin_<section>` … `%end_<section>` blocks. Keywords
are case-insensitive and booleans are `.true.` / `.false.`.

| Section | Holds |
|---|---|
| `%begin_control` | `basis`, `basis_type` (`cartesian`/`spherical`), `calculation`, `verbosity`, property switches (`polarizability`, `raman`, `laser_wavelength`) |
| `%begin_scf` | `scf_type`, `guess`, convergence, `engine`, `scf_mode`, `correlation` and its post-HF options, RI switches |
| `%begin_dft` | functional, grid, dispersion, TDDFT roots (`planck-dft` only) |
| `%begin_geom` | `coord_type`, `coord_units`, `use_symm`, `opt_coords`, `hessian`, `geomopt_grad_tol`, `electric_field` |
| `%begin_coords` | atom count, `charge multiplicity`, then one atom per line |
| `%begin_pcm` | C-PCM solvation (optional) |
| `%begin_constraints` | fixed bonds, angles, dihedrals or atoms for an internal-coordinate optimization (optional) |
| `%begin_bsse` | two-fragment counterpoise correction (optional) |
| `%begin_esp` | ESP / RESP charges, or the potential at given points (optional) |

`calculation` takes `energy`, `gradient`, `geomopt`, `freq`, `optfreq`,
`imagfollow` (`hartree-fock` only) or `tddft` (`planck-dft` only).

Basis sets are read from `basis-sets/`. They include STO-nG, the Pople sets,
Dunning `cc-pVXZ` / `aug-cc-pVXZ` / `cc-pCVXZ`, and def2 (with ECPs from Rb
onward). Use `basis_type spherical` for production work with polarized basis
sets. The full list is in [README.md § Basis Sets](README.md#basis-sets).

### 5. Recipes

Each recipe shows only the lines that differ from the water input above. The
named file runs as written.

#### Open-shell SCF

Set the multiplicity in `%begin_coords` (`0 3` is a neutral triplet) and pick
the reference:

```text
%begin_scf
    scf_type        uhf          # or rohf
    guess           sad
    stability_check .true.       # make sure the solution is a minimum
%end_scf
```

UHF prints `<S^2>`. `stability_follow .true.` rotates the orbitals off an
unstable solution and converges again. For a hard case, `level_shift 0.3` or
SOSCF (`scf_soscf_start 5`) usually helps.
Example: `tests/inputs/regression/open_shell/`.

#### Gradient and geometry optimization

```text
%begin_control
    calculation geomopt          # or gradient
%end_control

%begin_geom
    opt_coords  internal         # internal-coordinate BFGS; default cartesian
%end_geom
```

The optimizer stops when the largest gradient component falls below
`geomopt_grad_tol` (default 3e-4 Ha/Bohr, set in `%begin_geom`). Analytic
gradients cover HF, MP2, RI-MP2, KS, PCM, ECPs, D3/D4 and global double
hybrids. For constraints, add a `%begin_constraints` block (`b i j`, `a i j k`,
`d i j k l`, `f i`) and use `coord_type zmatrix`.
Examples: `tests/inputs/regression/geometry/`.

#### Frequencies, IR and Raman

```text
%begin_control
    calculation freq             # optfreq = optimize, then frequencies
    raman       .true.           # optional; IR intensities are always printed
%end_control
```

Closed-shell RHF uses the analytic Hessian. UHF, ROHF, KS, correlated and PCM
runs use a semi-numerical Hessian built from analytic gradients. Set
`hessian numerical` in `%begin_geom` to force the semi-numerical one. Add
`laser_wavelength 532` (nm) for Raman cross-sections at that wavelength.
Examples: `tests/inputs/regression/hessian/h2o2_rhf_analytic_ir_raman_631gd.hfinp`,
`tests/inputs/regression/spectroscopy/`.

#### MP2 and coupled cluster

```text
%begin_scf
    correlation ccsd(t)          # rmp2 | ump2 | ccsd | ccsd(t) | uccsd(t) | cc3 | cc4 | ...
%end_scf
```

- `rmp2` and `ump2` also give gradients, geometry optimizations and
  frequencies. Use `mp2_frozen N` to freeze the lowest N orbitals (energies
  only). On an ROHF reference, either keyword runs ROMP2.
- `ccsd(t)` and `uccsd(t)` are the generated CCSD with a batched (T).
- `ccN` runs CC truncated at excitation rank N, so `cc3` is full CCSDT and
  `cc4` is CCSDTQ. Ranks above 3 need a build configured with
  `-DPLANCK_CC_MAXORDER=4` or higher. The unrestricted `uccN` kernels need
  `-DPLANCK_CC_UCC=ON`.
- `cc_lambda .true.` solves the Λ equations, and `cc_density .true.` builds the
  CC 1-RDM, dipole and natural orbitals.
- Coupled cluster needs an RHF or UHF reference. ROHF-CC is not implemented.

Examples: `tests/inputs/regression/post_hf/h2o2_c1_rccsd_t_631g.hfinp`,
`tests/inputs/regression/post_hf/h2_rmp2_gradient.hfinp`.

#### CASSCF, RASSCF and FCI

```text
%begin_scf
    correlation casscf           # or rasscf | fci | fciqmc
    nactele     4
    nactorb     4
    nroots      1                # >1 = state-averaged; optional weights 0.5 0.5
%end_scf
```

These methods start from an RHF or ROHF reference. With ROHF, every unpaired
electron must sit in the active space. RASSCF adds `nras1`, `nras2`, `nras3`,
`max_holes` and `max_elec`. FCI needs no active-space keywords, but stops if the
determinant count exceeds `ci_max_dim`. `fcidump <path>` writes the
integrals in FCIDUMP format.
Examples: `tests/inputs/regression/post_hf/h2_cas22.hfinp`,
`tests/inputs/regression/post_hf/h2_fci_sto3g.hfinp`.

#### TDDFT

```text
%begin_control
    calculation tddft
%end_control

%begin_dft
    exchange    pbe0
    lr_nstates  5
    lr_method   casida           # or tda
    lr_spin     singlet          # RKS: singlet | triplet; UKS: spin_conserving
%end_dft
```

The output gives excitation energies, oscillator strengths and a broadened
UV-Vis spectrum, written to `<input>.uvvis.dat`. TDDFT works with global and
range-separated hybrids but refuses double hybrids and VV10.
Example: `tests/inputs/regression/dft/h2_dft_tddft_pbe.hfinp`.

#### Solvation (C-PCM)

```text
%begin_pcm
    model       pcm
    solvent     water            # or set dielectric directly
%end_pcm
```

PCM works for RHF, UHF, RKS and UKS energies, gradients, geometry optimizations
and frequencies. It is not available with ROHF, TDDFT or counterpoise.
Example: `tests/inputs/regression/dft/water_cation_uks_pbe_pcm_swig_gradient_631gd.hfinp`.

#### Dispersion

```text
%begin_dft
    exchange    b3lyp
    dispersion  d3bj             # d3zero | d3bj-atm | d3zero-atm | d4
%end_dft
```

The dispersion term enters energies, gradients and every geometry workflow.
Its parameters are chosen from the functional.
Examples: `tests/inputs/regression/dft/water_cation_uks_b3lyp_d4_sto3g.hfinp`.

#### Density fitting (RI)

```text
%begin_scf
    scf_ri_jk     .true.                    # RI-JK for HF and KS
    mp2_use_ri    .true.                    # RI-MP2
    mp2_ri_basis  def2-universal-JKFIT      # auxiliary basis, required
%end_scf
```

RI-JK and RI-MP2 cover energies, gradients, geometry optimizations and
frequencies. Name a JKFIT set for RI-JK and an RIFIT set (for example
`cc-pVDZ-RIFIT`) for RI-MP2.
Examples: `tests/inputs/regression/ri/`.

#### Counterpoise (BSSE)

```text
%begin_bsse
    fragment      1 2 3
    fragment      4 5 6
%end_bsse
```

The driver runs the dimer, both monomers and both ghosted monomers, then prints
the BSSE and the raw and corrected interaction energies. It works in both
binaries for single points. To place ghost atoms by hand, write `Gh(He)`,
`@He` or `He:`.
Example: `tests/inputs/regression/dft/water_dimer_rks_b3lyp_cp_ccpvdz.hfinp`.

#### Restart and basis-set stepping

Every converged run writes `<input>.hfchk`. In the next run, `guess read`
(or `guess density`) starts from that density. `guess full` also restores the
geometry, for example to run frequencies after a geometry optimization. If the
basis has changed, the old density is projected onto the new basis
automatically. Use `./build/chkdump file.hfchk` to inspect a checkpoint.

### 6. Performance and symmetry

- **Threads:** set `OMP_NUM_THREADS`. With OpenBLAS, also set
  `OPENBLAS_NUM_THREADS=1`. SCF energies do not depend on the thread count.
- **Large systems:** the conventional ERI tensor needs `nbasis⁴ × 8` bytes
  (800 MB at 100 functions). Above that size, use `scf_mode direct` (or
  `auto`) or RI-JK.
- **Engine:** `engine hgp` is usually fastest for contracted bases.
  `engine auto` picks an engine for each shell quartet.
- **Symmetry:** `use_symm .true.` detects the point group, labels orbitals
  and blocks the Fock matrix by irrep. With `scf_mode direct`, it also
  restricts the ERI loop to the symmetry-unique shell quartets. Ghost atoms
  turn symmetry off.

### 7. When something goes wrong

| Symptom | Try |
|---|---|
| SCF oscillates or hits `max_cycles` | `guess sad`, `level_shift 0.3`, `scf_soscf_start 5`, or a larger `diis_dim` |
| Open-shell energy looks too high | `stability_check .true.` (with `stability_follow .true.`) |
| Energy is wrong after a restart | delete the `.hfchk` file and run again from scratch |
| A feature exits with "not supported" | the combination is refused on purpose; the message names it |
| License not found | check `build/runtime/license.json`, or `<prefix>/license.json` for an installed copy |
| Basis set not found | unset a stale `BASIS_PATH` |
| `cc4` and higher are refused | rebuild with a larger `-DPLANCK_CC_MAXORDER` |

### 8. Further reading

- [README.md](README.md): installation options, every keyword, and annotated
  examples
- `docs/PLANCK_TEACHING_GUIDE.md`: the theory behind each method, mapped to
  the code
- `vault/Status/Completion.md` and `vault/Status/Open Work.md`: what is done
  and what is not
- `tests/inputs/regression/`: a tested input for nearly every feature
