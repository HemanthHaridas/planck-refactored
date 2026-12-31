### Planck

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20415504.svg)](https://doi.org/10.5281/zenodo.20415504)
[![Mirror to GitLab](https://github.com/HemanthHaridas/planck-refactored/actions/workflows/main.yml/badge.svg)](https://github.com/HemanthHaridas/planck-refactored/actions/workflows/main.yml)
[![CodeQL](https://github.com/HemanthHaridas/planck-refactored/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/HemanthHaridas/planck-refactored/actions/workflows/github-code-scanning/codeql)
[![pages-build-deployment](https://github.com/HemanthHaridas/planck-refactored/actions/workflows/pages/pages-build-deployment/badge.svg)](https://github.com/HemanthHaridas/planck-refactored/actions/workflows/pages/pages-build-deployment)
[![CMake on multiple platforms](https://github.com/HemanthHaridas/planck-refactored/actions/workflows/cmake-multi-platform.yml/badge.svg)](https://github.com/HemanthHaridas/planck-refactored/actions/workflows/cmake-multi-platform.yml)

<p align="justify">
A quantum chemistry program implementing restricted, unrestricted, and restricted open-shell Hartree-Fock SCF and Kohn-Sham DFT with dipole and quadrupole moment analysis, Mulliken population analysis, analytic nuclear gradients, geometry optimization, vibrational frequency analysis, DIIS and SOSCF convergence acceleration, symmetry detection, and binary checkpoint support.
</p>

### Features

<div align="justify">

- **RHF / ROHF / UHF** — closed-shell, restricted open-shell, and unrestricted Hartree-Fock; ROHF uses a Roothaan-type effective Fock construction with aufbau orbital reordering and DIIS convergence
- **RKS / UKS (Kohn-Sham DFT)** — closed-shell and open-shell Kohn-Sham SCF via the `planck-dft` executable; LDA, GGA, meta-GGA (τ-dependent, e.g. r2SCAN, TPSS, M06-L, M06-2X, M11, r2SCAN0, TPSSh), VV10 nonlocal correlation (ωB97M-V, B97M-V, ωB97X-V), global hybrid, range-separated hybrid, and double-hybrid exchange-correlation functionals through libxc; four grid quality presets (Coarse/Normal/Fine/UltraFine, default `pyscf-nwchem-2.13@fine`); arbitrary libxc functionals by name or integer ID; Grimme D3 and D4 dispersion. Range-separated hybrids, meta-GGAs (gradients/geomopt/frequencies on `grid ultrafine`), and VV10 support single-point, analytic gradient, geometry-optimization, frequency, and geomopt+frequency workflows (VV10 is refused in response workflows). Global RKS and UKS double hybrids support analytic gradients, geometry optimization, and semi-numerical frequencies on a streamed matrix-free path (all-active Cartesian; UKS DH gradients require the V4 grid with 135 radial shells)
- **PCM solvation** — self-consistent conductor-like polarizable continuum model (C-PCM on a SWIG cavity) for RHF/UHF/RKS/UKS energies, analytic gradients, geometry optimization, and frequencies (Cartesian and spherical) with user-defined dielectric, named solvents, atom-centered cavities, and surface discretization controls
- **BSSE / counterpoise correction** — ghost atoms (basis-only centers, requested as `Gh(X)`/`@X`/`X:`) and a two-fragment Boys-Bernardi counterpoise driver (`%begin_bsse`) that runs the dimer, isolated monomers, and ghosted monomers to report BSSE alongside the raw and CP-corrected interaction energies (with per-fragment frozen core `frozen a b` and SCF/correlation breakdown for correlated methods); HF, MP2, coupled cluster, FCI and Kohn-Sham (including double hybrids) single points, Cartesian and spherical, PySCF-validated
- **TDDFT / linear response** — full Casida and optional TDA excited-state roots on top of converged KS orbitals, with RKS singlet/triplet support, UKS spin-conserving response, semilocal XC kernels, global-hybrid and erf range-separated exact exchange (B3LYP, PBE0, HSE06, CAM-B3LYP, ωB97X), transition dipoles, oscillator strengths, wavelengths, and Gaussian-broadened UV-Vis spectra
- **Three integral engines** — Obara-Saika (`engine os`) for lightly-contracted bases; Head-Gordon-Pople (`engine hgp`) for routine contracted bases through 6-31G(d,p) and similar valence-double/triple-zeta sets, where the HRR is factored out of the primitive contraction loop and yields the lowest per-quartet cost in the low-to-medium angular-momentum regime; Rys quadrature (`engine rys`) for high angular momentum; automatic engine selection per shell quartet (`engine auto`)
- **Electric multipole moments** — dipole and quadrupole moment analysis after SCF convergence for both `hartree-fock` and `planck-dft`
- **Mulliken population analysis** — atomic gross populations, net charges, and (for UHF/ROHF) spin populations; printed when `print_populations true` or verbosity is `verbose`/`debug`
- **ESP-derived atomic charges (CHELPG and RESP)** — atomic charges fitted to reproduce the molecule's own electrostatic potential on a grid outside the van der Waals surface, via `%begin_esp`. Unlike Mulliken/Löwdin charges, which partition the density by basis-function ownership and are therefore basis-set dependent, these reproduce the observable a force field actually needs. Two grids: the CHELPG cubic lattice (Breneman-Wiberg) and rotationally-invariant Connolly/Merz-Kollman spherical shells. The total charge is imposed as a Lagrange multiplier, so it is satisfied exactly rather than approximately. Optional Bayly hyperbolic restraint (RESP) with equivalent-atom constraints. The section also evaluates the potential at explicitly listed points, cross-validated against PySCF's `int1e_grids` to ~5e-9
- **Conventional and Direct SCF** — ERI tensor stored once (conventional) or recomputed per iteration (direct); auto-selection based on system size
- **DIIS** — convergence acceleration with optional automatic subspace restart
- **SOSCF** — second-order (augmented-Hessian Newton) convergence acceleration for RHF, UHF, RKS, and UKS (LDA, GGA, global and range-separated hybrids; PCM and SAO blocking fall back to DIIS with a warning). Runs as a transient window (default 3 iterations) that hands back to DIIS to finish, matching the ORCA-style DIIS/SOSCF handoff, though a full unbounded SOSCF run converges to the same energy on its own. The switch from DIIS to SOSCF can be triggered at a fixed iteration or by the DIIS error norm dropping below a threshold. Off by default
- **Level shifting** — virtual orbital energy raising for open-shell convergence
- **Wavefunction stability analysis** — orbital-Hessian eigenvalue check after SCF for three RHF channels (real-internal singlet `A+B`, complex-internal singlet `A−B`, and external triplet `A^T−B^T` for RHF→UHF) and two UHF channels (spin-conserving internal and a diagonal-approximation external GHF check). When an instability is detected, optional detect-and-follow rotates the orbitals along the lowest unstable mode (using a two-step broken-symmetry guess for triplet RHF→UHF: π/8 β HOMO–LUMO mix + adaptive eigenvector rotation) and re-converges SCF
- **Symmetry detection** — point group via libmsym; standard-orientation coordinates
- **MO symmetry** — irreducible representation labels assigned to each converged orbital; non-Abelian groups automatically use the largest Abelian subgroup; linear molecules handled separately
- **Symmetry-adapted orbital (SAO) blocking** — the Fock matrix is block-diagonalized per irrep during SCF (RHF/UHF/ROHF and RKS/UKS), reducing diagonalization cost and giving clean per-orbital irrep labels
- **Full point-group ERI reduction** — direct-SCF Fock builds exploit the *entire* molecular point group (not just its D2h subgroup) via a petite-list / skeleton-Fock symmetrization scheme: only orbit-representative shell quartets are computed, then the skeleton Fock is projected back to the totally-symmetric component. Available for RHF and UHF (not ROHF) in both the Cartesian and real-spherical-harmonic basis, OpenMP-parallel and Schwarz-screened, with the density-independent skeleton persisted across SCF iterations. Validated through Td, Oh, and D3h against PySCF
- **Post-HF** — RMP2, UMP2, and semicanonical ROMP2 correlation energy corrections; RMP2 natural orbital analysis; analytic RMP2, UMP2, and RI-MP2 nuclear gradients (Cartesian and spherical); RCCSD, CCSD(T), and UCCSD(T) for canonical references; teaching-oriented determinant-space UCCSD/UCCSDT prototypes for small UHF systems; RCCSDT with automatic backend dispatch across three tiers (determinant-space prototype, tensor production solver, tensor-optimized ccgen-driven backend); RCCSDTQ (`correlation ccsdtq`/`cc4`) via the ccgen-generated arbitrary-order solver; unrestricted generated CC (`ucc2`…`ucc6`, spin-block-resolved) behind `-DPLANCK_CC_UCC=ON`; Λ-CC equations, unrelaxed 1-RDM, CC dipole, and natural orbitals (`cc_lambda`, `cc_density`); CASSCF and RASSCF multireference active-space calculations; full configuration interaction (FCI) over the entire MO space for small RHF/ROHF references; FCIQMC (stochastic FCI by walker sampling) for systems beyond exact diagonalization
- **Coupled cluster** — `RCCSD` is an iterative spin-orbital amplitude solver for canonical RHF references. `CCSD(T)` and `UCCSD(T)` (`correlation ccsd(t)` / `uccsd(t)`) combine generated CCSD with a batched perturbative triples correction, Cartesian and spherical. `RCCSDT` automatically selects between (1) a determinant-space teaching prototype (≤12 spin orbitals and ≤1200 determinants), (2) a tensor production backend (dressed-intermediate CCSD + staged T3 amplitude updates), and (3) a tensor-optimized backend that routes the ccgen-generated rank-3 kernels through the arbitrary-order harness (requires `-DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON`; selected automatically in a `-DPLANCK_CC_DRESS_OPERATORS=ON` build). The backend can be forced via the `rccsdt_backend` keyword in `%begin_scf` (`auto`, `determinant`, `tensor`, or `optimized`). `UCCSD` and `UCCSDT` currently use determinant-space prototypes aimed at small teaching examples and validation studies. **`RCCSDTQ`** (`correlation ccsdtq` or `cc4`; `cc3`/`ccsdt_gen`, `cc5`/`ccsdtqp`, and `cc6` select ranks 3, 5, and 6) routes through the ccgen-generated arbitrary-order RCC solver (Jacobi + DIIS on `ArbitraryOrderResiduals`), validated against FCI to all ten printed digits on small closed-shell systems. **Unrestricted generated CC** (`ucc2`…`ucc6`, one residual per stored spin block — `aaaa`/`abab`/`bbbb` — rather than one per rank) is available behind the opt-in `-DPLANCK_CC_UCC=ON` build flag (default off, zero footprint on a default build); `ucc4` matches FCI to all ten digits on an open-shell doublet. **Λ equations and CC properties** (`cc_lambda .true.`, `cc_density .true.`, generated RCC and UCC): solves the left-hand CC equations with T frozen and computes the unrelaxed 1-RDM, CC dipole moment, and CC natural orbitals at any generated rank, matching PySCF `make_rdm1`.
- **ccgen — symbolic coupled-cluster equation generator** — a Python package (`python/ccgen/`) that derives spin-orbital CC residual equations at arbitrary truncation order (CCD through CC6) directly from the normal-ordered Hamiltonian via Baker-Campbell-Hausdorff expansion, Wick contraction, canonicalization, and connectivity filtering. Supports algebraic optimizations (orbital-energy denominator collection, permutation-based term grouping, implicit antisymmetry exploitation), intermediate tensor extraction with layout hints, a contraction-path factorizer that mechanically derives the dressed-operator set for each rank (see below), and four tiers of C++ emission including a Planck-specific tensor emitter that targets `Tensor2D`/`Tensor4D`/`Tensor6D` and the production CC infrastructure in `src/post_hf/cc/`. Used to generate the warm-start kernels consumed by the tensor-optimized RCCSDT backend.
- **RMP2 natural orbitals** — natural orbital occupation numbers and coefficients printed after a single-point RMP2 run
- **CASSCF** — Complete Active Space SCF with full-CI, state-averaged (SA-CASSCF) roots, matrix-free second-order orbital optimization, and a dedicated active-integral-cache transform for the orbital-gradient/response hot path. Runs from either an RHF or an ROHF reference; open-shell (high-spin) systems are supported as long as the unpaired electrons live inside the active space, so the inactive core stays closed-shell and doubly occupied. Analytic nuclear gradients, geometry optimization, frequencies and imaginary-mode following for single-state CASSCF with exact integrals; workflows that move atoms run without symmetry and stop if CASSCF converges to a different solution. State-averaged, RASSCF and RI-CASSCF gradients are refused
- **RASSCF** — Restricted Active Space SCF extending CASSCF with RAS1/RAS2/RAS3 subspace partitioning and configurable hole/electron occupation restrictions; shares the CASSCF reference handling, so it also accepts RHF and ROHF references under the same closed-inactive-core condition
- **FCI** — Full Configuration Interaction: exact diagonalization of the electronic Hamiltonian in the determinant basis spanned by the *entire* MO space (no active-space truncation), built on the same determinant-string/Slater-Condon/Davidson engine as CASSCF. Works from a converged RHF or ROHF reference (open-shell included) and is single-point only. Because FCI spans the complete determinant space, its total energy is invariant to the choice of reference orbitals. Intended for small systems (the determinant count grows combinatorially); guarded by `ci_max_dim` and the packed-determinant orbital limit
- **FCIQMC** — stochastic Full CI by imaginary-time walker sampling (`correlation fciqmc`), for determinant spaces too large for exact diagonalization. Shares the same integral transform, determinant strings, and Slater-Condon matrix elements as FCI, so the two cannot disagree about the Hamiltonian being sampled — only about how it is solved. Two independent energy estimators (population-control shift energy and a projected energy against the dominant determinant) with Flyvbjerg-Petersen blocked error bars; population control with a target-tracking shift; optional initiator approximation; fixed-seed reproducibility. Eleven `fciqmc_*` input keywords control the walker population, timestep, shift damping/restoring, equilibration length, initiator threshold, spawn attempts, and RNG seed
- **Analytic nuclear gradients** — RHF, UHF, ROHF, RMP2, UMP2, RI-MP2, single-state CASSCF (exact integrals), RKS, UKS (LDA, GGA, meta-GGA on `grid ultrafine`, VV10, global and range-separated hybrids, global double hybrids), RI-JK, C-PCM, ECP, and D3/D4 dispersion (Cartesian and spherical, except double hybrids which are Cartesian)
- **Geometry optimization and transition-state search** — minimum optimization in Cartesian coordinates (L-BFGS) or redundant generalized internal coordinates (IC-BFGS) with optional constraints via `%begin_constraints`; transition-state search (`calculation tsopt`) via P-RFO with Bofill Hessian updates and a final frequency check
- **Vibrational frequency analysis, IR and Raman** — default analytic Hessian for RHF, RHF RI-JK, UHF, ROHF, RKS and UKS (`hessian auto`, with ECPs, symmetry, MPI, analytic IR, and for RHF analytic Raman including dynamic Raman at a laser wavelength); semi-numerical Hessian from central differences of analytic gradients for correlated methods, PCM, and Raman outside RHF; mass-weighted normal mode analysis with translational/rotational projection, frequencies in cm⁻¹, zero-point energy, IR intensities, and Raman activities/depolarization ratios (`raman .true.`, `laser_wavelength`)
- **Checkpoint system** — binary `.hfchk` files (version 9); same-basis restart, full geometry+density restart, and cross-basis density projection (Cartesian and spherical, with ECP core-count verification); `chkdump` tool exports formatted checkpoints and volumetric `.cube` files (`--density`, `--spin-density`, `--mo`, `--natural`, `--casscf-active`)
- **Interactive Workbench Visualizer** (`visualizer/`) — zero-dependency, 100% offline local Python web app with a custom Three.js WebGL2 renderer; reads `--json`, `.hfchk` v9, `.cube`, `.xyz`, and `.log` bundles; supports on-demand MO/density/spin-density/natural-orbital isosurfaces, IR/Raman/UV-Vis/IRC/GeomOpt/MO/CASSCF plots, synced side-by-side comparison with Kabsch RMSD alignment, and a geometry editor + `.hfinp` generator + live local job runner
- **Basis sets** — Gaussian94 (`.gbs`) format; STO-nG, Pople split-valence and triple-zeta (with diffuse/polarization variants), Dunning correlation-consistent, and Karlsruhe def2 families. def2 from Rb onward uses effective core potentials via libecpint, supported across HF, post-HF (MP2, CC, CASSCF), DFT, TDDFT, analytic gradients, geometry optimization, frequencies, checkpoints, and FCIDUMP. Missing sets are fetched automatically from the Basis Set Exchange at build time (see *Basis Sets* below)

</div>

### Documentation

- `docs/PLANCK_TEACHING_GUIDE.md` — high-level implementation and usage guide
- `docs/CCGEN_TEACHING_GUIDE.md` — theory-to-code walkthrough of the Python coupled-cluster equation generator
- `docs/README.md` — lightweight static-site export instructions for the documentation set
- `python/README.md` — full usage reference for the ccgen symbolic CC equation generator (API, CLI, emitter tiers, optimization passes, Planck integration workflows)

### Requirements

| Dependency | Version | Source |
|---|---|---|
| C++ compiler and standard library | C++23 (`std::expected`, `std::format`) | GCC ≥ 13; the macOS instructions use locally qualified GCC 15. Clang also needs a sufficiently recent C++ standard library. |
| CMake | ≥ 3.24 | System package manager |
| Python 3 | ≥ 3.10 | Optional but recommended — see below |
| BLAS and LAPACK | any | **Required.** Accelerate on macOS (found automatically); elsewhere a system OpenBLAS, preferably its OpenMP build (Debian/Ubuntu: `libopenblas-openmp-dev`), or reference LAPACK. Choose another with `-DBLA_VENDOR=...` |
| OpenSSL | any | Required; system package manager (licensed Boys core) |
| Eigen | 3.4.0 | Fetched automatically at configure time |
| libmsym | pinned 0.2.4 commit | Prepared at configure time |
| libxc | pinned commit | Prepared at configure time; linked by DFT targets |
| libecpint | pinned commit | Fetched automatically; ECP integrals (MIT, notice installed to `share/doc/planck`) |
| simple-dftd3 | 1.7.0 | Fetched automatically; D3 dispersion (LGPL-3.0-or-later). Needs a Fortran compiler (e.g. gfortran); without one the build continues with `PLANCK_WITH_DFTD3=OFF`. It is linked statically, so anyone who redistributes a built binary must meet the LGPL's terms for it |
| dftd4 | 4.3.1 | Fetched automatically; D4 dispersion (LGPL-3.0-or-later, same terms as simple-dftd3). Built on simple-dftd3's mctc-lib and Planck's BLAS/LAPACK; multicharge (EEQ charges) is prepared in the source cache. Off with `PLANCK_WITH_DFTD3` |
| OpenMP | any | Optional; included with GCC. The recipes below require detection explicitly. |
| Git | any recent version | Required to populate missing pinned dependency sources and to run cache tests. |

<p align="justify">
Python 3 is used at build time to run <code>ccgen</code>, which generates the
coupled-cluster kernels. It needs only the standard library — no NumPy, no
third-party packages. If CMake cannot find an interpreter the build still
succeeds and everything except the generated CC kernels is available. The ccgen
<em>test suite</em> has heavier optional dependencies (NumPy, and PySCF for the
cross-code validation gates); those are for development, not for building.
</p>

<p align="justify">
The first configure prepares pinned dependency sources in a cache. Subsequent
build directories can reuse that cache offline. See <em>Offline or air-gapped builds</em> below.
</p>

### Installation

These instructions build from source on Linux or macOS. You can compile Planck
and run its unlicensed checks without a license. Scientific executables need an
issued Boys-library license at runtime. Native Windows installation is not
qualified; the resource-discovery implementation alone does not establish Windows
support for the full application.

Use separate build directories when changing compilers or toolchains. All commands
below run from the repository root after cloning, unless stated otherwise.

#### 1. Install system dependencies

**Ubuntu 24.04 or a compatible Debian-based system:**

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential gfortran cmake git python3 python3-venv \
  libssl-dev libopenblas-openmp-dev ca-certificates curl

g++ --version
cmake --version
python3 --version
```

Check for GCC 13 or newer, CMake 3.24 or newer, and Python 3.10 or newer before
continuing. Older distributions may require a newer toolchain from their supported
package sources. The OpenMP OpenBLAS package avoids the extra pthread worker pool
inside Planck's own parallel regions. A Fortran compiler is needed for D3/D4.

**macOS with Homebrew:**

Install Apple's Command Line Tools first if they are not already available:

```bash
xcode-select --install
```

Then install the build tools and [Homebrew GCC 15](https://formulae.brew.sh/formula/gcc@15):

```bash
brew install gcc@15 cmake git python openssl@3
"$(brew --prefix gcc@15)/bin/g++-15" --version
cmake --version
python3 --version
```

Use the explicit Homebrew compiler paths in the configure command below; macOS's
`g++` command can select Apple Clang. BLAS/LAPACK come from the system Accelerate
framework, so a separate OpenBLAS installation is unnecessary for this recipe.
GCC supplies the C++, Fortran, and OpenMP tools used here.

Eigen, libmsym, libxc, libecpint, and enabled D3/D4 dependencies are prepared at
pinned revisions during configuration. They do not need separate system installs.
The first configuration needs network access unless its source cache is already
populated; see [offline builds](#offline-or-air-gapped-builds).

#### 2. Clone the repository

```bash
git clone --branch devel https://github.com/HemanthHaridas/planck-refactored.git
cd planck-refactored
```

#### 3. Configure a Release build

Choose **one** of the platform commands below. Both enable tests and the checkpoint
inspection tool, require OpenMP, and share downloaded source archives through a
cache outside the build directory. Each build still owns its compiled libraries.

**Linux / GCC:**

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_Fortran_COMPILER=gfortran \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/planck" \
  -DPLANCK_DEPENDENCY_CACHE="$HOME/.cache/planck/sources" \
  -DPython3_EXECUTABLE="$(command -v python3)" \
  -DBUILD_TESTING=ON -DBUILD_TOOLS=ON \
  -DUSE_OPENMP=ON -DCMAKE_REQUIRE_FIND_PACKAGE_OpenMP=ON
```

**macOS / Homebrew GCC 15:**

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$(brew --prefix gcc@15)/bin/gcc-15" \
  -DCMAKE_CXX_COMPILER="$(brew --prefix gcc@15)/bin/g++-15" \
  -DCMAKE_Fortran_COMPILER="$(brew --prefix gcc@15)/bin/gfortran-15" \
  -DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)" \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/planck" \
  -DPLANCK_DEPENDENCY_CACHE="$HOME/.cache/planck/sources" \
  -DPython3_EXECUTABLE="$(command -v python3)" \
  -DBUILD_TESTING=ON -DBUILD_TOOLS=ON \
  -DUSE_OPENMP=ON -DCMAKE_REQUIRE_FIND_PACKAGE_OpenMP=ON
```

Read the configure summary: OpenMP should be found, D3/D4 should remain enabled,
and `ccgen` should report the intended excitation ranks. The default
`PLANCK_CC_MAXORDER=3` generates through triples. For a smaller initial build that
only needs singles/doubles and CCSD(T), add `-DPLANCK_CC_MAXORDER=2`. Higher-rank
methods require a matching build; choose the rank before investing in compilation.

For an intentionally serial build, use a separate directory and replace the two
OpenMP settings with `-DUSE_OPENMP=OFF -DCMAKE_REQUIRE_FIND_PACKAGE_OpenMP=OFF`.
To omit dispersion and its Fortran dependencies, remove the explicit Fortran
compiler argument and add `-DPLANCK_WITH_DFTD3=OFF -DPLANCK_WITH_DFTD4=OFF`.
Without Fortran, configuration otherwise disables D3/D4 with a warning.

In-source builds (`cmake .`) are rejected. Configured headers live under
`build/generated/include`; dependencies build under `build/external`. Do not copy
compiled dependency directories between builds with different compilers/options.

#### 4. Build the applications

```bash
cmake --build build --target hartree-fock planck-dft chkdump --parallel 4
```

This builds the three application targets and their dependencies. The first build
can take substantial time, especially with higher CC ranks. Reduce `--parallel`
if compilation exhausts memory. Later builds in the same directory are incremental.
To build every enabled target, including unit-test executables, use
`cmake --build build --parallel 4`; the targeted command above does not build all
the tests.

| Binary | Purpose |
| --- | --- |
| `hartree-fock` | HF, post-HF correlation, gradients, geometry optimization, and frequencies |
| `planck-dft` | Kohn-Sham DFT, TDDFT, DFT gradients, and frequencies |
| `chkdump` | Checkpoint inspection; requires `BUILD_TOOLS=ON` |
| `planck-mpi` | Optional unified MPI front end; requires `BUILD_MPI=ON` and an MPI toolchain for distributed execution |

For MPI, use a separate configuration with `-DBUILD_MPI=ON` and
`-DCMAKE_REQUIRE_FIND_PACKAGE_MPI=ON`, then build `planck-mpi`. Without the second
setting, the project can produce a serial fallback when MPI is absent. Match the
MPI installation to the compiler/runtime and follow [the MPI guide](docs/HPC_MPI.md).
MPI was not requalified by the build-isolation change.

#### 5. Provision the build-tree license

Use your issued `license.json`; the build does not generate one. Replace the
source path below with the location of that file:

```bash
mkdir -p build/runtime
install -m 600 /path/to/issued/license.json build/runtime/license.json
```

The default uninstalled runtime is `build/runtime`, independent of the install
prefix. Alternatively, configure an existing runtime directory explicitly:

```bash
cmake -S . -B build -DPLANCK_BUILD_RUNTIME_DIR=/path/to/existing/runtime
cmake --build build --target hartree-fock planck-dft chkdump --parallel 4
```

That directory must contain `license.json`. The encrypted Boys library cache is
stored alongside it in `boys_cache`; its directory must be writable when the
loader needs to refresh the cache. Initial use can fetch the encrypted library,
and an old cache can require a refresh. Source-dependency offline mode does not
change this runtime freshness policy. Signature and expiry verification remain
mandatory. There is no environment variable that redirects the license or cache.

#### 6. Run from the build tree

Run these tracked examples to exercise HF/MP2 and, with D4 enabled, DFT:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  ./build/hartree-fock tests/inputs/regression/mp2_validation/val_h2.hfinp
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  ./build/planck-dft tests/inputs/regression/dft/water_rks_b3lyp_d4_sto3g.hfinp
```

Build-tree executables locate `basis-sets/` in the source checkout automatically;
`BASIS_PATH` is optional and overrides that location when explicitly set. Run a
user calculation with `./build/hartree-fock molecule.hfinp` or
`./build/planck-dft molecule.hfinp`. Choose the OpenMP thread count for the machine
and workload. [Verification commands](#running-the-tests) below check results
against the repository's references.

#### 7. Install for use outside the checkout

The configure recipes above select `$HOME/.local/planck`, so installation needs
no administrator privileges:

```bash
cmake --install build
install -m 600 /path/to/issued/license.json "$HOME/.local/planck/license.json"
export PATH="$HOME/.local/planck/bin:$PATH"
```

`cmake --install build --prefix /another/prefix` can override that destination.
If no prefix was supplied at configuration, Planck defaults to `install/` under
the source checkout. Always provision the license separately in the chosen prefix;
CMake does not copy licenses or runtime caches from the build tree.

| Installed path | Contents |
| --- | --- |
| `<prefix>/bin/` | Scientific executables and enabled tools |
| `<prefix>/share/basis-sets/` | Basis data used by installed executables |
| `<prefix>/share/doc/planck/libecpint-LICENSE` | The statically linked libecpint notice |
| `<prefix>/license.json` | Separately provisioned issued license |
| `<prefix>/boys_cache/` | Encrypted library cache populated by the runtime |

Installed executables locate resources relative to their real location in `bin`,
including when invoked through a symlink or from another working directory. Keep
this layout together when moving an installation. Do not move only the executable
into an arbitrary directory. Relocation on the same machine is qualified; moving
between machines also requires compatible system/compiler runtime libraries.
`BASIS_PATH` remains available, but is unnecessary for the installed basis data.

#### 8. Migrate an existing checkout

Use a fresh build directory for the first build with this layout, retaining the
old one until the new installation is verified. Reuse source archives through
`PLANCK_DEPENDENCY_CACHE` or seed them from existing Git checkouts as described in
[BUILD_ISOLATION.md](docs/BUILD_ISOLATION.md). Old `src/external` build products and
ignored source-tree generated headers are neither reused nor automatically deleted.

An existing license in the repository root or an old install prefix is no longer
selected just because `CMAKE_INSTALL_PREFIX` points there. Provision
`<build>/runtime/license.json`, or set `PLANCK_BUILD_RUNTIME_DIR` to the existing
licensed directory. Installed binaries still use `<prefix>/license.json`.

#### Installation troubleshooting

| Symptom | Check or correction |
| --- | --- |
| CMake is too old | Install CMake 3.24+ and check which `cmake` executable your shell selects. |
| `std::expected` or `std::format` is missing | Check both the compiler and C++ standard library; select the documented GCC toolchain in a fresh build directory. |
| OpenSSL, BLAS, or LAPACK is missing | Install the system development packages; on macOS use `OPENSSL_ROOT_DIR` from Homebrew. A custom BLAS can be selected with `BLA_VENDOR`. |
| OpenMP is missing or D3/D4 became disabled | Read the configure log; check the explicit C++/Fortran paths. Decide whether to install the missing compiler/runtime or intentionally disable those features. |
| Dependency download fails | Check connectivity, or prepare and select a complete source cache before enabling offline mode. An Eigen-only override does not supply the other dependencies. |
| Offline cache reports a missing or corrupt archive | Populate the named dependency online or from a pinned Git seed. Preserve archive/sidecar pairs; see the cache repair procedure in [BUILD_ISOLATION.md](docs/BUILD_ISOLATION.md). |
| Compiler is killed during a build | Lower `--parallel`; generated high-rank CC translation units can use substantial memory. |
| License cannot be found | Check `build/runtime/license.json`, the configured build runtime, or the installed prefix as appropriate. The working directory and `BASIS_PATH` do not select a license. |
| License is rejected or encrypted-library fetch fails | Use the issued valid license and inspect the loader's diagnostic; dependency offline mode does not bypass verification or runtime cache refresh. |
| Basis data cannot be found | Check for a stale `BASIS_PATH`; keep the checkout for build-tree use or the full `bin`/`share` installation layout for installed use. |
| CTest says an executable is missing | Build that test target or all enabled targets before running CTest; application-only builds omit most tests. |

### Build options

<p align="justify">
All options are set at configure time, e.g.
<code>cmake -B build . -DPLANCK_CC_MAXORDER=4</code>. The defaults are the
supported configuration; the coupled-cluster options mainly trade generation and
compile time for higher excitation ranks.
</p>

| Option | Default | Effect |
|---|---|---|
| `USE_OPENMP` | `ON` | OpenMP parallelism. Falls back cleanly if the compiler has no OpenMP — check the configure log for `Could NOT find OpenMP`, since a silent fallback leaves every pragma inert. |
| `USE_CUDA` | `OFF` | CUDA GPU acceleration (requires the CUDA toolkit). |
| `BUILD_TOOLS` | `ON` | Build `chkdump`. |
| `BUILD_MPI` | `OFF` | Build the unified `planck-mpi` front end. |
| `PLANCK_WITH_DFTD3` | `ON` | D3 dispersion through simple-dftd3. Switches itself off, with a configure warning, when no Fortran compiler is found; `dispersion` inputs then fail by name. |
| `PLANCK_WITH_DFTD4` | `ON` | D4 dispersion through dftd4. Needs `PLANCK_WITH_DFTD3` (it shares its mctc-lib) and switches off with it; `dispersion d4` then fails by name. |
| `PLANCK_EIGEN_BLAS` | `ON` | Route Eigen's matrix products through the required BLAS (`EIGEN_USE_BLAS`): RI-JK SCF and CC iterations run faster. `OFF` builds the pure-Eigen reference; results agree to roundoff, not bitwise. |
| `PLANCK_DEPENDENCY_CACHE` | `<build>/_source-cache` | Shared pinned source archives; set the same absolute path for builds that should reuse downloads. |
| `PLANCK_DEPENDENCIES_OFFLINE` | `OFF` | Require cached archives or local pinned seeds; never fetch missing dependency sources. |
| `PLANCK_DEPENDENCY_SEEDS` | empty | Directory of named local Git repositories used to populate missing source archives. |
| `PLANCK_BUILD_RUNTIME_DIR` | `<build>/runtime` | Uninstalled license/cache location; independent of the installation prefix. |
| `CMAKE_BUILD_TYPE` | *(empty)* | **Set this explicitly to `Release` for any timing or production run.** An empty value drops `-DNDEBUG`, which re-enables the CC tensor bounds assertions and makes benchmarks meaningless. |

#### Coupled-cluster kernel generation (ccgen)

RCC kernels are always spin-adapted. Dressed kernels use the derived route.
Existing caches with `PLANCK_CC_SPIN_ADAPT=ON` and
`PLANCK_CC_DRESSING=derived` migrate automatically; `OFF` and `recognized`
respectively fail with migration instructions. These are no longer build options.
See [supported generator modes](docs/CC_GENERATOR_MODES.md).

| Option | Default | Effect |
|---|---|---|
| `PLANCK_CC_MAXORDER` | `3` | Highest excitation rank to emit, 2–6 (2 = CCSD, 3 = CCSDT, 4 = CCSDTQ). Higher ranks cost substantial generation and compile time. |
| `PLANCK_CC_ENGINE` | `diagram` | Equation generator: `diagram` (default, ~200× faster at high rank) or `wick` (textbook). Residual-equal; gated by a wick-vs-diagram equality test. |
| `PLANCK_CC_DRESS_OPERATORS` | `OFF` | Emit dressed CC kernels (W/τ intermediates) instead of the flat residual. Measured 3.1–3.6× faster solves; costs ~9 s of generation at rank 3, ~62 s at rank 4. |
| `PLANCK_CC_ARBITRARY_LOWER_RANKS` | `OFF` | Also emit rank < 4 methods in arbitrary-order form, for cross-rank amplitude restart and the generated rank-3 route. |
| `PLANCK_CC_UCC` | `OFF` | Also emit unrestricted (spin-blocked) UCC kernels. Roughly triples generated-kernel compile time. |
| `PLANCK_CC_INCLUDE_INTERMEDIATES` | `OFF` | Emit ccgen CSE intermediate builders. Mutually exclusive with dressing. |
| `PLANCK_CC_INTERMEDIATE_THRESHOLD` | `5` | Minimum usage count for an extracted intermediate. |

<p align="justify">
Example — the fastest validated generated coupled-cluster configuration:
</p>

```bash
cmake -B build . \
  -DCMAKE_BUILD_TYPE=Release \
  -DPLANCK_CC_DRESS_OPERATORS=ON \
  -DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON
cmake --build build -j4
```

##### Environment variables read at code-generation time

<p align="justify">
Two ccgen knobs are environment variables read when the kernels are generated,
not CMake options. They must therefore be set on the <em>build</em> command, and
changing one requires regenerating (touch a ccgen source, or delete
<code>build/generated/cc/</code>).
</p>

| Variable | Default | Effect |
|---|---|---|
| `CCGEN_OMP_COLLAPSE` | unset (`0`) | Emit `#pragma omp parallel for collapse(N) schedule(static)` on each residual loop nest. **`3` is the measured value: 3.22× at 4 threads**, with energies bitwise identical across thread counts. `2` also works but is ~4 % slower. `0` emits no pragma. |
| `CCGEN_FUSE_LOOPS` | unset (`0`) | Fuse the N largest loop-signature groups into one nest each. Measured ~0 % at every size tested; kept as a compile-time and code-size lever, not a speed one. |

```bash
CCGEN_OMP_COLLAPSE=3 cmake --build build -j4     # threaded CC kernels
```

<p align="justify">
Threading the CC kernels needs OpenMP in the build (<code>USE_OPENMP=ON</code>,
the default — but check the configure log actually found it). It is off by
default because it is new; the generated kernels are otherwise byte-identical
without it. Full measurements and the determinism verification are in
<code>docs/CCGEN_GENERATED_CC_COST.md</code>.
</p>

### Offline or air-gapped builds

Prepare the source cache on a connected machine using the platform-specific
compiler arguments from the installation section. For a Linux/GCC example:

```bash
cmake -S . -B build-online \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ -DCMAKE_Fortran_COMPILER=gfortran \
  -DPLANCK_DEPENDENCY_CACHE="$HOME/.cache/planck/sources"
```

Configuration populates sources; a full application build is not needed just to
prepare the cache. Leave D3/D4 enabled with a working Fortran compiler if the
offline machine needs them. Copy the entire cache directory, including `.sha256`
sidecars, to a writable cache location on that machine. Install its system
compiler, CMake, Python, OpenSSL, and BLAS/LAPACK packages separately; the cache
contains source archives, not those packages or precompiled Planck executables.

On the offline machine, select the copied cache and an appropriate local toolchain:

```bash
cmake -S . -B build-offline \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ -DCMAKE_Fortran_COMPILER=gfortran \
  -DPLANCK_DEPENDENCY_CACHE=/path/to/copied/source-cache \
  -DPLANCK_DEPENDENCIES_OFFLINE=ON
cmake --build build-offline --target hartree-fock planck-dft chkdump --parallel 4
```

A missing or damaged archive fails with its dependency/path; offline mode never
tries a network fallback. Extracted sources and compiled libraries remain private
to each build. Independent configurations can share the archive cache and build
concurrently. Existing Git checkouts can populate the cache through
`PLANCK_DEPENDENCY_SEEDS`; [BUILD_ISOLATION.md](docs/BUILD_ISOLATION.md) lists the
required repository names and pin rules. `FETCHCONTENT_SOURCE_DIR_EIGEN` remains an
explicit developer override, but supplying only Eigen does not make the other
dependencies available offline.

Provision the scientific runtime separately. A valid license and a usable encrypted
Boys cache are still required, and the loader's freshness policy can require a
network refresh. `PLANCK_DEPENDENCIES_OFFLINE` applies only to dependency-source
preparation; it is not a guarantee of permanently network-free scientific startup.

### Running the tests

Reconfigure existing builds after updating the test definitions. With CMake
3.24–3.26, run `cmake -S . -B build` a second time after the initial configure
to populate the build-contract metadata, or pre-create the query as described in
[BUILD_CONTRACTS.md](docs/BUILD_CONTRACTS.md). CMake 3.27+ produces it on the first
configure.

**Early checks without a license:** the native runner builds exactly its selected
targets and rejects missing/skipped tests. Start from a configured build:

```bash
python3 tests/run_unlicensed_checks.py native --build-dir build --jobs 4
```

For the Python contracts and generator oracles, install test extras in an isolated
environment. These dependencies are not required to compile the applications:

```bash
python3 -m venv build/python-tests
build/python-tests/bin/python -m pip install -e './python[test]'
build/python-tests/bin/python tests/run_unlicensed_checks.py python
```

This group also requires CMake and a working C++ compiler for small isolated
build-contract fixtures; it does not build Planck's numerical executables.

Generated translation-unit checks also need a C++23 compiler and Eigen headers.
This example uses the Eigen source tree created by the default configure; replace
`g++` with the explicit Homebrew `g++-15` path on macOS:

```bash
CXX=g++ EIGEN_INCLUDE_DIR="$PWD/build/external/sources/eigen-3.4.0/eigen-3.4.0" \
  python3 tests/run_unlicensed_checks.py compiler
```

Use the actual Eigen directory if you supplied a source override. The optional
`extended` group additionally needs PySCF and the Python test extras; it runs the
rank-4 compiler and PySCF-backed generator checks. [CI.md](docs/CI.md) documents the
selection and why the entire historical generator suite is not one default gate.

**Licensed unit and numerical checks:** provision the build runtime license first,
then build all test executables before running CTest. Exclude the regression-suite
wrappers from CTest so they are not run again as part of the separate core gate:

```bash
cmake --build build --parallel 4
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  ctest --test-dir build --output-on-failure -E '^planck-regression-'
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  python3 tests/run_regressions.py --build-dir build --suite core
```

For a smaller numerical check, run named cases and inspect their pass/fail/skip
summary:

```bash
python3 tests/run_regressions.py --build-dir build --suite all \
  --case h2_rmp2_sto3g --case water_spherical_ccsd_sto3g
python3 tests/run_regressions.py --list
```

The regression runner selects the source basis directory unless `BASIS_PATH` is
already set. Cases requiring unavailable build options can be skipped; a skip is
not validation. `smoke` and `extended` suites are additional selections, not
substitutes for checking that the intended cases actually ran.

### Input File Format

<p align="justify">
Input files use an INI-style block format with the extension `.hfinp`. Each section is delimited by `%begin_[section]` and `%end_[section]` markers. Keywords are case-insensitive; boolean values accept `.true.` / `.false.`.
</p>

```
%begin_control
    ...
%end_control

%begin_scf
    ...
%end_scf

%begin_dft             (required for planck-dft; ignored by hartree-fock)
    ...
%end_dft

%begin_pcm             (optional)
    ...
%end_pcm

%begin_geom
    ...
%end_geom

%begin_coords
<natoms>
<charge>  <multiplicity>
<symbol>  <x>  <y>  <z>          # ghost atom: Gh(<symbol>) | @<symbol> | <symbol>:
...
%end_coords

%begin_constraints     (optional; IC geomopt only)
    ...
%end_constraints

%begin_bsse            (optional; runs counterpoise / BSSE correction)
%begin_esp             (optional; ESP/RESP atomic charges or potential at points)
    ...
%end_bsse
```

### Section: `%begin_control`

<p align="justify">
General calculation settings.
</p>

| Keyword | Type | Values | Default | Description |
|---|---|---|---|---|
| `basis` | string | any name in the `basis-sets/` manifest (e.g. `sto-3g`, `6-31g*`, `6-311g**`, `cc-pvtz`) | — | Basis set name. Missing sets are fetched from the Basis Set Exchange at build time; see *Basis Sets* below for the full list and how to add more. |
| `basis_type` | enum | `cartesian`, `spherical` | `cartesian` | Angular function type. `spherical` uses real solid harmonics (2L+1 functions per shell), removing the lower-angular-momentum contamination of the Cartesian set; fully supported across SCF, SAO blocking, MO irreps, full point-group ERI reduction, and post-HF. |
| `calculation` | enum | `energy`/`sp`, `gradient`/`grad`, `geomopt`/`opt`, `tsopt`, `freq`/`frequency`, `optfreq`/`geomoptfreq`/`geomopt+freq`, `imagfollow`/`imag_follow`/`irc_follow`, `tddft`/`td-dft`/`linearresponse`/`linear_response`/`lr` | — | Calculation type. `gradient` computes the analytic nuclear gradient and stops. `geomopt` optimizes the geometry to a minimum. `tsopt` runs a P-RFO transition-state search with Bofill Hessian updates followed by a frequency check requiring one imaginary mode. `freq` computes the Hessian (analytic by default for closed-shell RHF / RHF RI-JK via `hessian auto`, semi-numerical otherwise), vibrational frequencies, IR intensities, and optional Raman activities. `optfreq` performs geometry optimization followed by frequency analysis. `imagfollow` follows the lowest imaginary frequency mode downhill. `tddft` runs the linear-response excited-state solver in `planck-dft` (RKS singlet/triplet and UKS spin-conserving, Casida or TDA). |
| `verbosity` | enum | `silent`, `minimal`, `normal`, `verbose`, `debug` | `minimal` | Output level |
| `basis_path` | string | filesystem path | compiled-in | Override the basis set search directory |
| `print_populations` | bool | `.true.`, `.false.` | `.false.` | Print Mulliken population analysis after SCF convergence. Enabled automatically when `verbosity verbose` or `verbosity debug`. |

### Section: `%begin_scf`

<p align="justify">
SCF procedure and convergence settings.
</p>

| Keyword | Type | Values | Default | Description |
|---|---|---|---|---|
| `scf_type` | enum | `rhf`/`rks`, `rohf`, `uhf`/`uks` | `rhf` | Wavefunction type. `rks`/`uks` are aliases for `rhf`/`uhf` when using `planck-dft`. `rohf`: restricted open-shell HF (Roothaan effective Fock with SAO blocking; full point-group ERI reduction is RHF/UHF only). Analytic nuclear gradients, geometry optimization, and vibrational frequencies are supported for ROHF in both the Cartesian and spherical basis. FCI, CASSCF, and RASSCF run from an ROHF reference (the MCSCF methods require the unpaired electrons to sit inside the active space so the inactive core stays closed-shell). `correlation rmp2` (or `ump2`) on ROHF runs semicanonical ROMP2 (UMP2 doubles on semicanonical orbitals plus the singles from their f_ov; equal to PySCF `mp.RMP2` on ROHF), single points only. Coupled cluster, stability analysis, and PCM are not yet supported for ROHF. |
| `engine` | enum | `os` / `obara-saika`, `hgp` / `head-gordon-pople`, `rys` / `rys-quadrature`, `auto` | `os` | Two-electron integral engine. `os`: Obara-Saika algorithm. `hgp`: Head-Gordon-Pople (HRR factored outside the primitive contraction loops; best per-quartet cost for routine contracted bases through 6-31G(d,p)). `rys`: Rys quadrature (preferred at high angular momentum). `auto`: selects the engine per shell quartet based on angular momentum. |
| `correlation` | enum | `rmp2`, `ump2`, `ccsd`, `uccsd`, `ccsd(t)`, `uccsd(t)`, `ccsdt`, `uccsdt`, `cc3`/`ccsdt_gen`, `ccsdtq`/`cc4`, `ccsdtqp`/`cc5`, `cc6`, `ucc2`…`ucc6` (aliases `uccsd_gen`, `uccsdt_gen`, `uccsdtq_gen`), `casscf`, `rasscf`, `fci`, `fciqmc` | none | Post-HF method. `rmp2`/`ump2`: Møller-Plesset second-order correction; both support `calculation gradient`, `geomopt`, and `freq` (Cartesian and spherical, dense and RI-MP2). `ccsd`: restricted coupled cluster with singles and doubles for canonical RHF references. `uccsd`: unrestricted coupled cluster with singles and doubles for canonical UHF references; currently implemented as a determinant-space teaching prototype for small systems. `ccsd(t)`/`uccsd(t)`: generated CCSD plus batched perturbative triples for canonical RHF/UHF references (Cartesian and spherical). `ccsdt`: restricted coupled cluster with singles, doubles, and triples; automatically dispatches to a determinant-space teaching prototype for tiny RHF systems (≤12 spin orbitals and ≤1200 determinants) or to a tensor production backend (dressed-intermediate CCSD followed by staged T3 amplitude updates) for larger systems. A third tensor-optimized backend, which runs the ccgen-generated rank-3 kernels through the arbitrary-order harness, can be selected via `rccsdt_backend optimized` in `%begin_scf` (needs `-DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON`). `uccsdt`: unrestricted coupled cluster with singles, doubles, and triples for canonical UHF references; currently implemented as a determinant-space teaching prototype for small systems. `ccsdtq` (alias `cc4`): restricted coupled cluster through quadruples for canonical RHF references, driven by the arbitrary-order solver consuming ccgen-generated residuals; single-point energies only. `cc3`/`ccsdt_gen`, `cc5`/`ccsdtqp`, and `cc6` run the same generated solver at ranks 3, 5, and 6 (rank 3 needs `-DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON`; ranks above 4 need `PLANCK_CC_MAXORDER` raised). `ucc2`–`ucc6`: generated unrestricted CC for canonical UHF references, behind `-DPLANCK_CC_UCC=ON`. `fciqmc`: stochastic FCI by walker sampling (see the FCIQMC example). `casscf`: Complete Active Space SCF (requires `nactele`, `nactorb`); runs from an RHF or ROHF reference, with high-spin open-shell systems supported when the unpaired electrons are in the active space (closed, doubly-occupied inactive core); single-state CASSCF with exact integrals supports analytic gradients, geomopt, frequencies, and imaginary-mode following. `rasscf`: Restricted Active Space SCF (requires `nactele`, `nactorb`, `nras1`, `nras2`, `nras3`); same RHF/ROHF reference handling as `casscf`. `fci`: Full Configuration Interaction over the whole MO space for a converged RHF or ROHF reference (open-shell supported); single-point only. The FCI total energy is invariant to the reference orbitals. Honors `nroots` (lowest roots to report), `ci_max_dim` (determinant-count cap), and `target_irrep`. No active-space keywords are needed. |
| `rccsdt_backend` | enum | `auto`, `determinant`, `tensor`, `optimized` | `auto` | Override the automatic `RCCSDT` backend selection (`determinant` prototype, `tensor` production solver, or `optimized` ccgen-generated rank-3 harness). |
| `nactele` | int | ≥ 1 | — | Number of active electrons for CASSCF/RASSCF |
| `nactorb` | int | ≥ 1 | — | Number of active orbitals for CASSCF/RASSCF |
| `cc_lambda` | bool | `.true.`, `.false.` | `.false.` | After a generated RCC or UCC T solve (`ccsd_gen`, `cc2`…`cc6`, `uccsd_gen`, `ucc2`…`ucc6`), solve the Λ (left-hand) equations with T frozen and log the rms of each λ block. |
| `cc_density` | bool | `.true.`, `.false.` | `.false.` | Build the unrelaxed CC 1-RDM from the converged T and Λ amplitudes (implies `cc_lambda .true.`), and report the CC dipole moment and natural orbitals. |
| `nroots` | int | ≥ 1 | `1` | Number of CI roots for state-averaged CASSCF (SA-CASSCF). `1` = single-state CASSCF. |
| `weights` | float list | space-separated | equal | SA-CASSCF state-averaging weights, one per root. Automatically normalized to sum to 1. Defaults to equal weights if omitted or if the count does not match `nroots`. |
| `core_irrep_counts` | irrep list | `irrep=N ...` | — | Explicit per-irrep counts of doubly occupied (core) orbitals, e.g. `A1=3 B1=1`. Overrides energy-sorted inference. |
| `active_irrep_counts` | irrep list | `irrep=N ...` | — | Explicit per-irrep counts of active orbitals, e.g. `A1=2 B1=2`. Overrides energy-sorted inference. |
| `mo_permutation` | int list | space-separated | — | Zero-based MO indices specifying the reordering applied before the MCSCF loop. |
| `ci_max_dim` | int | ≥ 1 | auto | Maximum Davidson CI subspace dimension. |
| `target_irrep` | string | irrep label | — | Target irrep for CI diagonalization (e.g. `A1`). |
| `nras1` | int | ≥ 0 | `0` | RASSCF: number of orbitals in the RAS1 subspace (high-occupancy, hole-restricted). `nras1 + nras2 + nras3` must equal `nactorb`. |
| `nras2` | int | ≥ 0 | `0` | RASSCF: number of orbitals in the RAS2 subspace (full CAS, unrestricted). |
| `nras3` | int | ≥ 0 | `0` | RASSCF: number of orbitals in the RAS3 subspace (low-occupancy, particle-restricted). |
| `max_holes` | int | ≥ 0 | `2` | RASSCF: maximum number of holes allowed in the RAS1 subspace. |
| `max_elec` | int | ≥ 0 | `2` | RASSCF: maximum number of electrons allowed in the RAS3 subspace. |
| `mcscf_max_iter` | int | ≥ 1 | `100` | Maximum CASSCF macro-iterations |
| `mcscf_micro_per_macro` | int | ≥ 1 | `4` | Micro-iterations per macro-iteration |
| `tol_mcscf_energy` | float | > 0 | `1e-8` | CASSCF energy convergence threshold in Hartree |
| `tol_mcscf_grad` | float | > 0 | `1e-5` | CASSCF orbital gradient convergence threshold |
| `mcscf_max_rot` | float | > 0 | `0.20` | CASSCF orbital trust-region cap (max absolute κ element per macro step). |
| `mcscf_accept_uphill` | bool | `.true.`, `.false.` | `.false.` | Opt-in SA-CASSCF basin-escape mode: allows bounded uphill trial acceptance when it reduces worst per-root orbital gradients. |
| `mcscf_uphill_max_eh` | float | > 0 | `5e-3` | Maximum allowed uphill \u0394E (Eh) per macro step when `mcscf_accept_uphill .true.` is enabled. |
| `use_diis` | bool | `.true.`, `.false.` | `.true.` | Enable DIIS convergence acceleration |
| `diis_dim` | int | ≥ 2 | `8` | Maximum DIIS subspace size |
| `diis_restart` | float | ≥ 0 | `2.0` | Clear the DIIS subspace when the error grows by more than this factor relative to the previous iteration. Set to `0` to disable. |
| `scf_soscf_start` | int | ≥ 0 | `0` | RHF, UHF, RKS, and UKS (UHF: not with an active level shift; all: not with PCM or SAO blocking, which fall back to DIIS). Fixed iteration at which SCF switches from DIIS to a second-order (SOSCF) augmented-Hessian orbital step. `0` disables SOSCF entirely (pure DIIS). Superseded by `scf_soscf_diis_tol` when that is nonzero. |
| `scf_soscf_cycles` | int | ≥ 1 | `3` | RHF, UHF, RKS, and UKS (see `scf_soscf_start`). Number of consecutive SOSCF iterations before handing control back to DIIS (the DIIS subspace is cleared on handoff). SOSCF run to full, unbounded convergence with no handoff reaches the same energy but converges more slowly in practice than the default transient-window handoff. |
| `scf_soscf_diis_tol` | float | ≥ 0 | `0.0` | RHF, UHF, RKS, and UKS (see `scf_soscf_start`). Switch from DIIS to SOSCF once the DIIS error norm (‖FPS−SPF‖) drops below this value and `scf_soscf_min_iter` iterations have passed. `0` disables the criterion, falling back to the fixed `scf_soscf_start` iteration. |
| `scf_soscf_min_iter` | int | ≥ 0 | `2` | RHF, UHF, RKS, and UKS (see `scf_soscf_start`). Minimum iteration count before `scf_soscf_diis_tol` is allowed to trigger the switch to SOSCF. |
| `level_shift` | float | ≥ 0.0 | `0.0` | Virtual orbital level shift in Hartree. Raises virtual MO energies to widen the HOMO–LUMO gap and suppress orbital swapping. Recommended `0.2`–`0.5` for open-shell systems. Set to `0` to disable. |
| `max_cycles` | int | ≥ 1 | auto | Maximum SCF iterations |
| `tol_energy` | float | > 0 | `1e-10` | Energy convergence threshold in Hartree |
| `tol_density` | float | > 0 | `1e-10` | Density matrix convergence threshold (RMS and max element) |
| `scf_mode` | enum | `conventional`, `direct`, `auto` | `conventional` | ERI strategy. `conventional`: build the full ERI tensor once before the SCF loop (fast per-iteration, higher memory). `direct`: recompute ERIs every iteration (low memory, slower); with `use_symm .true.` this is the path that engages the full point-group ERI reduction. `auto`: selects based on system size. |
| `tol_eri` | float | > 0 | `1e-10` | ERI screening threshold |
| `threshold` | int | ≥ 1 | `100` | Basis function count cutoff used by `scf_mode auto` to decide between conventional and direct. |
| `guess` | enum | `hcore`, `sad`, `density`, `full` | `hcore` | Initial density guess. `sad`: Superposition of Atomic Densities. `density`: load density matrix from checkpoint. `full`: restore geometry and density from checkpoint. Falls back to `hcore` if the checkpoint is missing or incompatible. Cross-basis projection is applied automatically when the checkpoint basis differs from the current basis. Known limitation: `guess sad` can false-converge to the wrong RHF stationary point for some tiny isolated closed-shell atoms (for example lone He/cc-pVDZ), while `guess hcore` matches the PySCF RHF reference. The BSSE / counterpoise driver therefore forces `hcore` for its sub-calculations as a workaround. |
| `save_checkpoint` | bool | `.true.`, `.false.` | `.true.` | Write a `.hfchk` checkpoint file after successful convergence |
| `stability_check` | bool | `.true.`, `.false.` | `.false.` | Run wavefunction stability analysis after SCF convergence. Builds or applies the orbital Hessian in occupied-virtual MO space and reports the lowest eigenvalue of each channel (three RHF channels for closed-shell references, two UHF channels for unrestricted references, one internal channel for ROHF; in `planck-dft`, matrix-free Davidson on the RKS→RKS, RKS→UKS, and UKS spin-conserving channels including the analytic XC kernel, Cartesian and spherical). Negative eigenvalues indicate an orbital rotation that lowers the energy. |
| `stability_follow` | bool | `.true.`, `.false.` | `.false.` | When an instability is detected, rotate the orbitals along the lowest unstable mode and re-run SCF. For external triplet RHF→UHF instabilities, Planck promotes the calculator to UHF and applies a two-step broken-symmetry guess (π/8 β HOMO–LUMO mix + adaptive ±step·R rotation). For internal instabilities, the rotation is applied within the same SCF type (ROHF rotates its common orbitals). Each follow runs the mode in both directions and keeps the lower energy. In `hartree-fock` the analysis runs again after each follow, which repeats while an instability remains, up to four times. Implies `stability_check`. |

### Section: `%begin_dft`

<p align="justify">
Kohn-Sham DFT settings. Only read by `planck-dft`; ignored by `hartree-fock`. The `scf_type` keyword in `%begin_scf` controls the reference: `rhf` → RKS (restricted), `uhf` → UKS (unrestricted).
</p>

| Keyword | Type | Values | Default | Description |
|---|---|---|---|---|
| `grid` / `grid_level` | enum | `coarse`, `normal`, `fine`, `ultrafine` | `fine` | Molecular integration grid quality (PySCF levels 1/3/5/7). Higher quality uses more radial shells and angular points; see grid preset table below. |
| `grid_angular_points` | int | `0`, or a supported Lebedev size (e.g. `590`, `974`, `1454`, `2030`) | `0` | `0` keeps preset pruning. A nonzero size uses that many angular points on every radial shell of every atom, without light-atom reduction. Radial quadrature and Becke partitioning remain unchanged. Intended for controlled angular convergence; increases grid memory and cost. |
| `grid_radial_points` | int | `0`, or a positive shell count | `0` | `0` uses the preset’s element-dependent radial count. A positive value uses that many Treutler–Ahlrichs radial shells for every atom, retaining the selected angular policy and Becke partitioning. Intended for controlled radial convergence; fixed throughout SCF and geometry displacements. |
| `grid_policy` | enum | `legacy`, `legacy-no-light-reduction`, `legacy-unpruned-max`, `pyscf-nwchem-2.13`, `g4-3-v4` | `pyscf-nwchem-2.13` | Versioned angular-pruning schedule. The default is PySCF's own grid (`_default_ang` + `nwchem_prune`): at the default `fine` its gradient orientation noise is ≤ 3.1e-6 Ha/Bohr, and Planck's energy equals PySCF's at the same level. `legacy` was the default before 2026-11-29; its gradients depend on orientation by 4–13e-4 Ha/Bohr. To reproduce an old result, set both `grid normal` and `grid_policy legacy`. `g4-3-v4` is a qualified opt-in policy, required (with `grid_radial_points 135` and no `grid_angular_points`) for UKS double-hybrid gradients; see `docs/DFT_GRID_CONVERGENCE.md` and `docs/DFT_DEFAULT_GRID_SCOPE.md`. `legacy-no-light-reduction` and `legacy-unpruned-max` are diagnostic candidates for convergence and attribution studies only. |
| `exchange` | enum/string | built-in aliases such as `slater`/`lda`, `b88`/`becke88`, `pw91`, `pbe`, `b3lyp`, `pbe0`/`pbeh`, `hse06`, `b2plyp`; or any libxc name | `pbe` | Exchange or combined exchange-correlation functional. Combined XC entries such as `b3lyp`, `pbe0`, `hse06`, and `b2plyp` ignore the separate `correlation` keyword. Unknown strings are resolved through libxc by name. |
| `correlation` | enum/string | `vwn`/`vwn5`, `lyp`, `p86`, `pw91`, `pbe`; or any libxc name | `pbe` | Correlation functional |
| `exchange_id` | int | any libxc integer ID | — | Use an arbitrary libxc exchange functional by its integer identifier. Overrides `exchange`. |
| `correlation_id` | int | any libxc integer ID | — | Use an arbitrary libxc correlation functional by its integer identifier. Overrides `correlation`. |
| `lr_nstates` / `tddft_nstates` / `nstates` / `nroots` | int | ≥ 1 | `5` | Number of TDDFT roots to solve for `calculation tddft` / `linearresponse`. |
| `root` | int | ≥ 1 | all solved roots | Optional 1-based TDDFT root selector. When set, Planck still solves enough roots to reach the requested state but reports only that root. |
| `lr_method` / `tddft_method` | enum | `casida`, `full`, `tda` | `casida` | Linear-response solver form. `casida`/`full` solves the full \(A/B\) problem; `tda` diagonalizes the Hermitian \(A\) block only. |
| `lr_spin` / `tddft_spin` | enum | `auto`, `singlet`, `triplet`, `spin_conserving` | `auto` | Spin channel for TDDFT response. `auto` resolves to `singlet` for RKS and `spin_conserving` for UKS. `triplet` is currently available for closed-shell RKS only. |
| `use_sao_blocking` | bool | `.true.`, `.false.` | `.true.` | Enable symmetry-adapted AO blocking for the Coulomb matrix assembly. |
| `print_grid_summary` | bool | `.true.`, `.false.` | `.true.` | Print a per-atom grid point count summary before the KS iterations. |
| `save_checkpoint` | bool | `.true.`, `.false.` | `.false.` | Write a `.dftchk` checkpoint file after successful convergence. |
| `dispersion` | enum | `none`, `d3bj`, `d3zero`, `d3bj-atm`, `d3zero-atm`, `d4` | `none` | Grimme D3 correction with Becke-Johnson or zero damping (`-atm` adds the three-body term), or D4 (EEQ charges for the molecule's total charge, three-body term on, as dftd4 defaults). Included in the energy, gradient, geometry optimization and frequencies, and printed as `Dispersion Energy`. |
| `dispersion_functional` | string | any simple-dftd3 / dftd4 parameter-set name | derived | Parameters to use. By default derived from the functional (`b3lyp`, `pbe0`, `hse06`, `b2plyp`, `pbe`, `blyp`, `bp86`, `r2scan`, ...); a functional without parameters is rejected by name. |

<p align="justify">
Range-separated hybrids, meta-GGAs (gradients/geomopt/frequencies on `grid ultrafine`),
VV10 nonlocal correlation, and global RKS/UKS double hybrids (Cartesian all-active;
UKS DH gradients on `grid_policy g4-3-v4` with `grid_radial_points 135`) all support
single-point energies, analytic gradients, geometry optimization, frequencies, and
geomopt+frequency. TDDFT / linear response supports semilocal (LDA, GGA, meta-GGA),
global-hybrid, and erf range-separated functionals; double hybrids and VV10 are
rejected for TDDFT. Yukawa/Gaussian screened-exchange functionals and
Laplacian-dependent meta-GGAs are rejected in every workflow.
`imagfollow` is not implemented in `planck-dft`.
</p>

### Section: `%begin_pcm`

<p align="justify">
Optional continuum-solvation settings for a self-consistent conductor-like PCM (C-PCM) surface model on a SWIG cavity. Supported for RHF, UHF, RKS, and UKS energies, analytic gradients, geometry optimization, and frequencies in both Cartesian and spherical bases. Not yet supported with ROHF, post-HF, TDDFT, double-hybrid gradients, counterpoise, or imaginary-mode following.
</p>

| Keyword | Type | Values | Default | Description |
|---|---|---|---|---|
| `model` | enum | `pcm`, `cpcm`, `none` | `none` | Solvation model selector. `pcm` and `cpcm` map to the same C-PCM: f(ε) = (ε−1)/ε on a SWIG cavity (Lange-Herbert switching function and Gaussian surface charges, the same scheme as PySCF's default C-PCM). |
| `solvent` | string | `water`, `acetonitrile`, `methanol`, `ethanol`, `dmso`, `dichloromethane`, `chloroform`, `thf`, `toluene`, `benzene`, `hexane` | — | Named solvent shortcut that sets the dielectric constant. |
| `dielectric` / `epsilon` / `eps` | float | > 1 | `1.0` | Dielectric constant of the continuum. Overrides the solvent preset when both are given. |
| `cavity_scale` | float | > 0 | `1.2` | Scale factor applied to the atom-centered radii (modified Bondi: Bondi with H = 1.1 Å) used to build the PCM cavity. |
| `surface_points` / `surface_points_per_atom` | int | Lebedev size | `302` | Lebedev points per atomic sphere before the switching function fades out buried points. Must be a Lebedev size with a SWIG constant: 6, 14, 26, 38, 50, 86, 110, 146, 170, 194, 302, 350, 434, 590, or larger (74, 230 and 266 are rejected). |

#### DFT grid presets

| Preset | Typical angular pts (heavy atom) | Radial shells |
|---|---|---|
| `coarse` | 110 | ~28–33 |
| `normal` | 194 | ~32–37 |
| `fine` | 302 | ~36–41 |
| `ultrafine` | 590 | ~40–45 |

#### Common functional combinations

| Name | `exchange` | `correlation` | Type |
|---|---|---|---|
| SVWN | `slater` | `vwn5` | LDA |
| BLYP | `b88` | `lyp` | GGA |
| BP86 | `b88` | `p86` | GGA |
| BPW91 | `b88` | `pw91` | GGA |
| PW91 | `pw91` | `pw91` | GGA |
| PBE | `pbe` | `pbe` | GGA (default) |
| B3LYP | `b3lyp` | ignored | Global hybrid GGA |
| PBE0 | `pbe0` | ignored | Global hybrid GGA |
| HSE06 | `hse06` | ignored | Range-separated hybrid GGA |
| B2PLYP | `b2plyp` | ignored | Double-hybrid GGA |

<p align="justify">
For cross-code DFT comparisons, matching the SCF convergence threshold alone is
not enough: different molecular quadrature grids can shift total energies by
\(10^{-3}\) Eh on coarse settings. The PySCF equivalence tests in
`tests/pyscf/` therefore force `fine` grids on both sides, where Planck and
PySCF agree again at the \(10^{-6}\) to \(10^{-7}\) Eh level for B3LYP, HSE06,
and B2PLYP on the current H\(_2\)/STO-3G fixtures.
</p>

### Section: `%begin_geom`

<p align="justify">
Molecular geometry options.
</p>

| Keyword | Type | Values | Default | Description |
|---|---|---|---|---|
| `coord_type` | enum | `cartesian`, `zmatrix` / `internal` | `cartesian` | Coordinate specification type |
| `coord_units` | enum | `angstrom`, `bohr` | `angstrom` | Units for input coordinates |
| `use_symm` | bool | `.true.`, `.false.` | `.true.` | Detect molecular point group and reorient to standard frame |
| `opt_coords` | enum | `cartesian`, `internal` / `ic` / `gic` | `cartesian` | Coordinate system for geometry optimization. `cartesian`: Cartesian coordinates. `internal`: redundant generalized internal coordinates (bonds, bends, torsions). Only used when `calculation geomopt`. |
| `imag_follow_step` | float | > 0 | `0.1` | Step size along the imaginary frequency mode for `calculation imagfollow`. |

### Section: `%begin_constraints` (optional)

<p align="justify">
Geometry constraints for IC-BFGS optimization. This section is only valid when `opt_coords internal` and `coord_type zmatrix` are set; the program will exit with an error if constraints are present without both of these options. Atom indices are 1-based. Lines starting with `#` are treated as comments and ignored.
</p>

| Line format | Constraint type | Description |
|---|---|---|
| `b  i  j` | Bond | Fix the distance between atoms `i` and `j` |
| `a  i  j  k` | Angle | Fix the angle at atoms `i`–`j`–`k` (`j` is the vertex) |
| `d  i  j  k  l` | Dihedral | Fix the dihedral angle `i`–`j`–`k`–`l` |
| `f  i` | Frozen atom | Hold all three Cartesian DOFs of atom `i` fixed |

<p align="justify">
Example — fix the O–H bond length (atoms 1–2) and freeze the oxygen (atom 1):
</p>

```
%begin_constraints
    b  1  2   # fix O-H1 bond
    f  1      # freeze oxygen
%end_constraints
```

### Section: `%begin_coords`

<p align="justify">
Molecular geometry specification. The header lines are the same for both coordinate types:
</p>

```
<natoms>
<charge>  <multiplicity>
```

<div align="justify">

- **natoms** — number of atoms (integer)
- **charge** — total molecular charge (integer, can be negative)
- **multiplicity** — spin multiplicity M = 2S+1 (integer ≥ 1; 1 = singlet, 2 = doublet, 3 = triplet)

</div>

#### Cartesian format (`coord_type cartesian`)

```
<symbol>  <x>  <y>  <z>
...
```

<p align="justify">
Each subsequent line gives the element symbol and x, y, z coordinates in the units from `coord_units`.
</p>

<p align="justify">
An element symbol may be marked as a <strong>ghost atom</strong> — a center that
keeps its basis functions but carries no nuclear charge and no electrons — using
any of <code>Gh(&lt;symbol&gt;)</code>, <code>@&lt;symbol&gt;</code>, or
<code>&lt;symbol&gt;:</code>. Ghost atoms are used for basis-set superposition
error studies and counterpoise corrections (see <code>%begin_bsse</code>). When
any ghost atom is present, point-group symmetry is automatically disabled.
</p>

#### Z-matrix format (`coord_type zmatrix`)

```
<symbol>
<symbol>  <i1>  <r>
<symbol>  <i1>  <r>   <i2>  <angle>
<symbol>  <i1>  <r>   <i2>  <angle>   <i3>  <dihedral>
...
```

<div align="justify">

- `i1`, `i2`, `i3` — 1-based indices of reference atoms
- `r` — bond length to atom `i1` (units from `coord_units`)
- `angle` — bond angle at `i1` relative to `i2` (degrees)
- `dihedral` — dihedral angle about the `i1`–`i2` bond relative to `i3` (degrees)

</div>

<p align="justify">
Example (water):
</p>

```
3
0   1
O
H  1  0.9572
H  1  0.9572  2  104.52
```

### Section: `%begin_esp` (optional)

<p align="justify">
Electrostatic-potential analysis. Either evaluates the potential at explicitly
listed points, or generates a sampling grid and fits atomic charges that
reproduce the potential on it. Mulliken and Löwdin charges partition the density
by which basis function owns it, which makes them basis-set dependent; ESP
charges instead reproduce the field the molecule actually presents to its
surroundings, which is what a force field needs.
</p>

<p align="justify">
<code>grid</code> and explicit <code>point</code> lines are mutually exclusive
and the parser rejects inputs that give both, rather than silently mixing a
diagnostic point list into a charge fit.
</p>

| Keyword | Type | Values | Default | Description |
|---|---|---|---|---|
| `grid` | enum | `chelpg`, `connolly`/`mk`, `none` | `none` | Sampling grid. `chelpg` is the Breneman-Wiberg cubic lattice; `connolly` is nested Merz-Kollman spherical shells. **Prefer `connolly`**: the cubic lattice is not rotationally symmetric, so its charges depend on the molecule's orientation in the lab frame by 3-7% on an unfittable field, and that does not converge away with finer spacing. |
| `point` | 3 floats | any coordinate | — | One evaluation point, repeatable. Reports the potential rather than fitting charges. |
| `units` | enum | `bohr`/`au`, `angstrom`/`ang` | `bohr` | Units of the `point` coordinates. Must appear before any `point` line. |
| `grid_spacing` | float | > 0 | `0.3` | CHELPG lattice spacing in Angstrom |
| `grid_headspace` | float | > 0 | `2.8` | CHELPG sampling depth in Angstrom beyond the van der Waals surface |
| `shell_scales` | floats | > 0 | `1.4 1.6 1.8 2.0` | Connolly shell radii, as multiples of the van der Waals radius |
| `points_per_shell` | int | > 0 | `200` | Fibonacci-sphere points per atom per Connolly shell |
| `radius_scale` | float | > 0 | `1.0` | Multiplies the tabulated van der Waals radius for both grids, mirroring `cavity_scale` in `%begin_pcm` |
| `resp` | bool | `.true.`, `.false.` | `.false.` | Add the Bayly hyperbolic restraint to the fit |
| `resp_strength` | float | ≥ 0 | `0.0005` | Restraint strength *a* in atomic units (Bayly stage 1) |
| `resp_tightness` | float | > 0 | `0.1` | Restraint width *b* in atomic units |
| `resp_exempt_hydrogen` | bool | `.true.`, `.false.` | `.true.` | Exempt hydrogens from the restraint. The restraint exists to tame buried heavy atoms that the potential barely constrains; hydrogens sit on the surface where the data is good. |
| `equivalent` | ints | 1-based atom indices | — | Force the listed atoms to share one charge, repeatable. These are hard constraints in the same Lagrange block as the total charge, so grouped atoms agree exactly rather than approximately. |
| `include_reaction_field` | bool | `.true.`, `.false.` | `.false.` | Under `%begin_pcm`, add the PCM reaction field `sum_i q_i erf(xi_i \|r - s_i\|)/\|r - s_i\|` to the fitted potential, giving the total in-solvent potential instead of the solute one. No effect without a solvation model. See below. |

```
%begin_esp
    grid             connolly
    shell_scales     1.4 1.6 1.8 2.0
    points_per_shell 200
    resp             .true.
    resp_strength    0.0005
    equivalent       2 3
%end_esp
```

<p align="justify">
Buried atoms fit poorly and that is not a defect: an atom with little grid in
its neighbourhood has almost no leverage on the potential, so its charge is
poorly determined and the unrestrained fit is free to give it a large value
cancelled by its neighbours. Those charges reproduce the ESP but transfer badly.
Removing that freedom is exactly what the RESP restraint is for.
</p>

<p align="justify">
The section works in both binaries — <code>hartree-fock</code> and
<code>planck-dft</code> share one reporter, so an RKS/UKS run reports ESP and
RESP charges exactly as an RHF/UHF one does.
</p>

<p align="justify">
<b>Under PCM, two different potentials exist and the report says which it
printed.</b> The fitted density is solvent-polarized — the reaction field enters
the Fock every SCF iteration — but the potential itself is the gas-phase form
<code>phi = nuc - el</code>, excluding the reaction field's own contribution.
That is the right quantity for deriving force-field charges, because the
AMBER/RESP convention fits the polarized solute <i>without</i> the continuum:
an MD run supplies the solvent explicitly and would otherwise count it twice.
It is not the total in-solvent potential another code would print, which is what
<code>include_reaction_field</code> selects.
</p>

<p align="justify">
<b>Expect near-zero charges from <code>include_reaction_field</code>, and a fit
RRMS near 1.0.</b> That is the screening, not a defect: a conductor-like
continuum cancels most of the solute's field outside the cavity, so there is
very little potential left for an atomic-charge model to reproduce. Use the
default for force-field parameters; use this one to compare a potential against
another code.
</p>

### Section: `%begin_bsse` (optional)

<p align="justify">
Requests a Boys-Bernardi counterpoise / BSSE correction. When present, the driver
runs five SCF calculations — the dimer, each isolated monomer, and each monomer in
the full dimer basis (the partner kept as ghost atoms) — and reports the BSSE
together with the raw and counterpoise-corrected interaction energies. Works with
RHF/UHF/ROHF, all-electron MP2, coupled cluster and FCI in <code>hartree-fock</code>, and with
Kohn-Sham functionals in <code>planck-dft</code>, double hybrids included. Two fragments, frozen
at the input geometry. For a correlated method the report also gives the SCF and correlation
parts of the BSSE and the interaction energies, and <code>--json</code> writes all of them.
CASSCF, RASSCF, FCIQMC, RI, and any calculation other than <code>energy</code> are refused.
With an open-shell fragment, a correlated method needs <code>scf_type uhf</code> and its
unrestricted form.
</p>

```
%begin_bsse
    fragment      1 2 3            # 1-based atom indices, fragment A
    fragment      4 5 6            # fragment B
    charge        0 0              # optional, per fragment (default 0)
    multiplicity  1 1              # optional, per fragment (default 1)
    frozen        1 1              # with mp2_frozen: each fragment's frozen-core count
%end_bsse
```

<div align="justify">

- **fragment** — one line per fragment listing its atoms by 1-based index. Exactly two `fragment` lines are required, and together they must include every atom exactly once.
- **charge** — optional per-fragment charges for the monomer sub-calculations (one value per fragment). Defaults to 0 for each fragment.
- **multiplicity** — optional per-fragment spin multiplicities (one value per fragment, ≥ 1). Defaults to 1. A fragment with multiplicity > 1 is run as UHF.
- **frozen** — the frozen-core count of each fragment, required with `mp2_frozen`. The dimer freezes their sum, which must equal `mp2_frozen` (a count, not an orbital list); each monomer, ghosted or not, freezes its own.

</div>

<p align="justify">
The isolated-monomer sub-calculations use the <code>hcore</code> initial guess
regardless of the parent <code>guess</code> setting; see the note on the
<code>guess</code> keyword for why.
</p>

### Basis Sets

<p align="justify">
Basis set files are in Gaussian94 (`.gbs`) format and are installed to `<prefix>/share/basis-sets/`. The build system fetches missing basis sets automatically from the [Basis Set Exchange](https://www.basissetexchange.org/) before compiling.
</p>

#### Prerequisite — `basis-set-exchange`

<p align="justify">
The automatic fetch requires the `bse` command-line tool, which is part of the `basis-set-exchange` Python package. Install it once before building:
</p>

```bash
pip install basis-set-exchange
```

<p align="justify">
Verify the install:
</p>

```bash
bse --version
```

#### How automatic fetching works

<p align="justify">
The file `basis-sets/basis` is a plain-text manifest — one basis set name per line. Missing basis sets are downloaded automatically during the first `cmake --build build`. Already-present files are never re-fetched. You can also trigger the fetch manually:
</p>

```bash
cmake --build build --target fetch-basis-sets
```

#### Adding a new basis set

<div align="justify">

1. Add its name (exactly as `bse` recognises it) on a new line in `basis-sets/basis`.
2. Re-run `cmake --build build` — the missing file is fetched and the build proceeds.

</div>

#### Included basis sets

| Family | Sets |
|---|---|
| STO-nG (minimal) | `STO-2G`, `STO-3G`, `STO-3G*`, `STO-4G`, `STO-5G`, `STO-6G` |
| Pople split-valence | `3-21G`, `4-31G`, `5-21G`, `6-21G`, `6-31G`, `6-31G*`, `6-31G**`, `6-31G(d,p)`, `6-31G(2df,p)`, `6-31G(3df,3pd)`, `6-31+G`, `6-31+G*`, `6-31+G**`, `6-31++G`, `6-31++G*`, `6-31++G**`, and J-basis variants |
| Pople triple-zeta | `6-311G`, `6-311G*`, `6-311G**`, `6-311G(d,p)`, `6-311G(2df,2pd)`, `6-311+G`, `6-311+G*`, `6-311+G**`, `6-311++G`, `6-311++G*`, `6-311++G**`, `6-311++G(2d,2p)`, `6-311++G(3df,3pd)`, and J/RIFIT variants |
| Dunning cc | `cc-pVDZ`, `cc-pVTZ`, `cc-pVQZ`, `cc-pV5Z`, `cc-pV6Z`, `cc-pV8Z`, `cc-pV9Z` |
| Core-valence Dunning | `cc-pCVDZ`, `cc-pCVTZ`, `cc-pCVQZ`, `cc-pCV5Z` |
| Augmented Dunning | `aug-cc-pVDZ`, `aug-cc-pVTZ`, `aug-cc-pVQZ`, `aug-cc-pV5Z`, `aug-cc-pV6Z`, `aug-cc-pV7Z` |
| Augmented core-valence Dunning | `aug-cc-pCVDZ`, `aug-cc-pCVTZ`, `aug-cc-pCVQZ`, `aug-cc-pCV5Z` |
| Karlsruhe def2 (H–Rn) | `def2-SVP`, `def2-SVPD`, `def2-TZVP`, `def2-TZVPP`, `def2-QZVP`. Rb onward carry ECPs, supported across HF, post-HF (MP2, CC, CASSCF), DFT, TDDFT, analytic gradients, geometry optimization, frequencies, checkpoints, and FCIDUMP |

### Checkpoint System

<p align="justify">
After a successful SCF, a binary checkpoint file `<input_stem>.hfchk` is written automatically (when `save_checkpoint .true.`).
</p>

### Same-basis restart

<p align="justify">
Set `guess read` in the next run with the same basis and geometry to restart from the saved density.
</p>

### Cross-basis projection (density projection)

<p align="justify">
To warm-start a larger basis from a converged smaller-basis checkpoint:
</p>

<div align="justify">

1. Converge in the small basis with `save_checkpoint .true.`
2. Change `basis` to the larger set and add `guess read`
3. Run — Planck detects the basis-size mismatch and projects the density into the new basis automatically
</div>

### Examples

### RHF single point — water, STO-3G

```
%begin_control
    basis       sto-3g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type    rhf
    use_diis    .true.
    diis_dim    8
    engine      os
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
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

<p align="justify">
After the converged energy table, Planck prints a dipole and quadrupole report automatically. The dipole block includes electronic, nuclear, and total components in atomic units and Debye. The quadrupole block reports the traceless Cartesian tensor in atomic units.
</p>

### RHF single point with SOSCF — water, 6-31G

<p align="justify">
Switches from DIIS to a second-order (augmented-Hessian) orbital step once the DIIS error drops below <code>scf_soscf_diis_tol</code>, runs <code>scf_soscf_cycles</code> SOSCF iterations, then hands back to DIIS to finish. Converges to the same energy as pure DIIS, typically in fewer iterations on systems where DIIS alone needs many cycles to close the last few digits.
</p>

```
%begin_control
    basis       6-31g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type          rhf
    use_diis          .true.
    diis_dim          8
    scf_soscf_diis_tol 0.05
    scf_soscf_min_iter 2
    scf_soscf_cycles   3
    engine            os
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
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

### RKS single point — water, PBE/STO-3G

<p align="justify">
Run with `./build/planck-dft water_dft.hfinp`. The `%begin_dft` block selects the functional and grid; `scf_type rhf` in `%begin_scf` selects the RKS (restricted) reference.
</p>

```
%begin_control
    basis       sto-3g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type    rhf
    use_diis    .true.
    diis_dim    8
    engine      os
%end_scf

%begin_dft
    exchange    pbe
    correlation pbe
    grid        normal
%end_dft

%begin_geom
    coord_type  cartesian
    coord_units angstrom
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

### RKS single point — water, SVWN/STO-3G (pure LDA)

```
%begin_dft
    exchange    slater
    correlation vwn5
    grid        normal
%end_dft
```

### UHF triplet — open-shell water, 6-31G

```
%begin_control
    basis       6-31g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type     uhf
    use_diis     .true.
    diis_dim     8
    engine       os
    level_shift  0.3
    diis_restart 2.0
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .true.
%end_geom

%begin_coords
3
0   3
O     0.000000    0.000000     0.117176
H     0.000000    0.756950    -0.468703
H     0.000000   -0.756950    -0.468703
%end_coords
```

### ROHF doublet — water radical cation, STO-3G

```
%begin_control
    basis       sto-3g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type         rohf
    use_diis         .true.
    diis_dim         8
    engine           os
    print_populations .true.
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .true.
%end_geom

%begin_coords
3
1   2
O     0.000000    0.000000     0.117176
H     0.000000    0.756950    -0.468703
H     0.000000   -0.756950    -0.468703
%end_coords
```

### Wavefunction stability — twisted ethylene, 3-21G

<p align="justify">
Set <code>stability_check .true.</code> to print the orbital-Hessian lowest eigenvalues after SCF convergence. Set <code>stability_follow .true.</code> to additionally rotate along any unstable mode and re-converge — this is the standard escape path when HCore lands on a broken-symmetry stationary point. Twisted ethylene is the canonical demonstration: HCore + <code>use_symm .false.</code> reaches a charge-localized RHF that is real-internally unstable, complex-internally unstable, and triplet-externally unstable; the follow promotes to UHF and re-converges to a real spin-broken stationary point.
</p>

```
%begin_control
    basis       3-21g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type           rhf
    use_diis           .true.
    diis_dim           8
    engine             os
    guess              hcore
    max_cycles         100
    stability_check    .true.
    stability_follow   .true.
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .false.
%end_geom

%begin_coords
6
0   1
C    -0.669500    0.000000    0.000000
C     0.669500    0.000000    0.000000
H    -1.233698    0.927942    0.000000
H    -1.233698   -0.927942    0.000000
H     1.233698    0.000000    0.927942
H     1.233698    0.000000   -0.927942
%end_coords
```

<p align="justify">
The teaching guide chapter <em>Wavefunction Stability Analysis</em> derives the three RHF channels, explains the SVD-based orbital rotation, and walks through a four-basis sweep that isolates a DIIS limit-cycle pathology specific to STO-3G with the HCore guess.
</p>

### Analytic gradient — water, STO-3G

RHF, UHF, RMP2, and UMP2 gradients use the same `calculation gradient` entry point. Add `correlation rmp2` for a closed-shell MP2 gradient or `correlation ump2` for an open-shell UHF/UMP2 gradient.

```
%begin_control
    basis       sto-3g
    calculation gradient
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type    rhf
    use_diis    .true.
    diis_dim    8
    engine      os
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .false.
%end_geom

%begin_coords
3
0   1
O     0.000000     0.000000     0.100000
H     0.800000     0.000000    -0.500000
H    -0.800000     0.000000    -0.500000
%end_coords
```

For an open-shell UMP2 gradient, use a UHF reference and request UMP2 in the SCF block:

```
%begin_control
    basis       sto-3g
    calculation gradient
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type      uhf
    correlation   ump2
    engine        os
    level_shift   0.3
    diis_restart  2.0
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .true.
%end_geom

%begin_coords
3
1   2
O     0.000000    0.000000     0.117176
H     0.000000    0.756950    -0.468703
H     0.000000   -0.756950    -0.468703
%end_coords
```

### Geometry optimization — Cartesian

<p align="justify">
Set `calculation geomopt`. The optimizer converges when the maximum Cartesian gradient component falls below `grad_tol` (default 3×10⁻⁴ Ha/Bohr):
</p>

```
%begin_control
    basis       sto-3g
    calculation geomopt
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type    rhf
    use_diis    .true.
    diis_dim    8
    engine      os
    guess       hcore
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .false.
%end_geom

%begin_coords
3
0   1
O     0.000000     0.000000     0.100000
H     0.800000     0.000000    -0.500000
H    -0.800000     0.000000    -0.500000
%end_coords
```

### Geometry optimization — internal coordinates (GIC)

<p align="justify">
Add `opt_coords internal` in `%begin_geom`. Bonds, valence bends, and proper torsions are detected automatically:
</p>

```
%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .false.
    opt_coords  internal
%end_geom
```

### Constrained geometry optimization — fixed bond

<p align="justify">
Requires `opt_coords internal` and `coord_type zmatrix`. The `%begin_constraints` block lists one constraint per line using 1-based atom indices. Here both O–H bonds are held fixed:
</p>

```
%begin_control
    basis       sto-3g
    calculation geomopt
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type    rhf
    use_diis    .true.
    diis_dim    8
    engine      os
    guess       hcore
%end_scf

%begin_geom
    coord_type  zmatrix
    coord_units angstrom
    use_symm    .false.
    opt_coords  internal
%end_geom

%begin_coords
3
0   1
O
H  1  0.9572
H  1  0.9572  2  104.52
%end_coords

%begin_constraints
    b  1  2   # fix O-H1 bond length
    b  1  3   # fix O-H2 bond length
%end_constraints
```

### Vibrational frequency analysis — water, STO-3G

<p align="justify">
Set `calculation freq` to compute the Hessian (analytic by default for closed-shell RHF and RHF RI-JK via `hessian auto`, semi-numerical otherwise) and perform normal mode analysis (including IR intensities and optional Raman activities). For best results run at an optimized geometry:
</p>

```
%begin_control
    basis       sto-3g
    calculation freq
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type    rhf
    use_diis    .true.
    diis_dim    8
    engine      os
    guess       hcore
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .false.
%end_geom

%begin_coords
3
0   1
O     0.000000     0.000000     0.000000
H     0.000000     0.756951     0.585766
H     0.000000    -0.756951     0.585766
%end_coords
```

<p align="justify">
Expected output at the HF/STO-3G optimized geometry:
</p>

```
[INF]  Vibrational Frequencies :
[INF]    Molecule: non-linear (6 T+R modes removed, 3 vibrational modes)
[INF]      Mode    Frequency (cm⁻¹)
[INF]         1         1749.xx
[INF]         2         3949.xx
[INF]         3         4131.xx
[INF]  Zero-point energy :  0.020xxx Eh  (12.xx kcal/mol)
```

<p align="justify">
The finite-difference step size can be changed with `hessian_step` in `%begin_control` (default 5×10⁻³ Bohr). Imaginary frequencies are printed as negative values.
</p>

### CASSCF active-space — water, CAS(4,4)/STO-3G

<p align="justify">
Set `correlation casscf` and specify the active space with `nactele` and `nactorb`. The CASSCF wavefunction is built on top of a converged RHF reference:
</p>

```
%begin_control
    basis       sto-3g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type           rhf
    correlation        casscf
    use_diis           .true.
    diis_dim           8
    engine             os
    guess              hcore
    nactele            4
    nactorb            4
    nroots             1
    mcscf_max_iter     200
    mcscf_micro_per_macro  4
    tol_mcscf_energy   1e-8
    tol_mcscf_grad     1e-4
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .true.
%end_geom

%begin_coords
3
0   1
O    0.000000    0.000000    0.117176
H    0.000000    0.757005   -0.468704
H    0.000000   -0.757005   -0.468704
%end_coords
```

<p align="justify">
Expected energy: `E(CASSCF) ≈ -74.9760 Eh` for H₂O CAS(4,4)/STO-3G.
</p>

### SA-CASSCF SAD-start basins — monotone vs uphill-enabled

<p align="justify">
For water CAS(4,4)/STO-3G with `guess sad` and `nroots 2`, two SA stationary
basins are observed:
</p>

<div align="justify">

- **Monotone mode** (`mcscf_accept_uphill .false.`, default): converges near
  `-74.7751378 Eh` (upper/local basin).
- **Uphill-enabled mode** (`mcscf_accept_uphill .true.`): converges near
  `-74.7877865 Eh` (deeper basin, matching PySCF SAD-start).

</div>

<p align="justify">
This behavior is intentional and regression-gated with two fixtures:
`water_cas44_sto3g_sa2_sad.hfinp` (original monotone path) and
`water_cas44_sto3g_sa2_sad_uphill.hfinp` (uphill-enabled path). The paired
cases ensure both optimizer modes remain stable.
</p>

### CASSCF correlated π-orbitals — twisted ethylene, CAS(2,2)/STO-3G

<p align="justify">
Twisted ethylene (90° C–C torsion) is a classic multireference system: at the perpendicular geometry the π and π* orbitals become exactly degenerate, making a single-determinant RHF description qualitatively wrong. A CAS(2,2) active space — two electrons in the two frontier π-type orbitals — correctly captures this near-degeneracy correlation.
</p>

<p align="justify">
The two active π-type orbitals are exactly degenerate at the 90° twisted geometry. The CASSCF wavefunction distributes the two active electrons equally across both orbitals, recovering the correct diradical character of the twisted state.
</p>

| MO 8 (π-type active orbital) | MO 9 (π-type active orbital) |
|:---:|:---:|
| ![MO 8](mo8.png) | ![MO 9](mo9.png) |

<p align="justify">
The two orbitals are degenerate at the 90° twisted geometry and together span the active space of the CAS(2,2) wavefunction. Visualized from a CASSCF/STO-3G checkpoint using `chkdump --casscf-active` and rendered in VMD.
</p>

### Full Configuration Interaction — water, STO-3G

<p align="justify">
Set <code>correlation fci</code> on a converged RHF or ROHF reference. FCI diagonalizes the electronic Hamiltonian exactly within the <em>entire</em> MO space — no active-space truncation — using the same determinant-string / Slater-Condon / Davidson engine CASSCF uses internally. It is single-point only, and the determinant count grows combinatorially, so it is intended for small systems; `ci_max_dim` and the packed-determinant orbital limit (31 spatial orbitals) guard against attempting a run that would not fit in memory.
</p>

```
%begin_control
    basis       sto-3g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type    rhf
    correlation fci
    use_diis    .true.
    diis_dim    8
    engine      os
    guess       hcore
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .false.
%end_geom

%begin_coords
3
0   1
O    0.000000    0.000000    0.117176
H    0.000000    0.757005   -0.468704
H    0.000000   -0.757005   -0.468704
%end_coords
```

<p align="justify">
Expected energy: `E(FCI) = -75.0124130264 Eh` for H₂O/STO-3G — the exact ground-state energy in this basis, lower than the RHF energy by construction.
</p>

### FCIQMC — stochastic FCI on a system beyond exact diagonalization

<p align="justify">
Set <code>correlation fciqmc</code> to sample the FCI wavefunction with a population of signed walkers instead of diagonalizing the Hamiltonian directly. The propagator, excitation generator, and Slater-Condon matrix elements are shared with the deterministic FCI path, so a comparison between the two is a test of sampling, not of two different physics engines. Two independent estimators are printed at the end of the run — a population-control **shift energy** and a **projected energy** against the dominant determinant — each with a blocked (Flyvbjerg-Petersen) standard error, because successive Monte Carlo iterations are correlated and a naive `σ/√n` understates the true uncertainty.
</p>

```
%begin_control
    basis       sto-3g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type    rhf
    correlation fciqmc
    ci_max_dim  200000

    fciqmc_walkers         10000
    fciqmc_timestep        0.001
    fciqmc_shift_damping   0.3
    fciqmc_shift_restoring 0.05
    fciqmc_shift_interval  5
    fciqmc_granularity     1.0
    fciqmc_initiator       0.0
    fciqmc_equilibration   20000
    fciqmc_steps           30000
    fciqmc_spawn_attempts  1
    fciqmc_seed            20250901

    use_diis    .true.
    diis_dim    8
    engine      os
    guess       hcore
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .false.
%end_geom

%begin_coords
2
0   1
N     0.000000     0.000000     0.000000
N     0.000000     0.000000     1.098000
%end_coords
```

<p align="justify">
On N₂/STO-3G (10 orbitals, 7α/7β, 14 400 determinants — large enough that a 10 000-walker population is a genuine statistical sample rather than coverage of the whole space), both estimators agree with the exact FCI energy `-107.6529998854 Eh` to within half a standard deviation. <code>fciqmc_seed</code> is user-visible on purpose: a run with the same seed reproduces its trajectory bitwise, which is the contract the fixed-seed regression gate checks.
</p>

| Keyword | Meaning |
|---|---|
| `fciqmc_walkers` | target total walker population held by shift feedback |
| `fciqmc_timestep` | imaginary-time step Δτ |
| `fciqmc_shift_damping` / `fciqmc_shift_restoring` | population-control feedback gains |
| `fciqmc_shift_interval` | steps between shift updates |
| `fciqmc_granularity` | stochastic-rounding quantum for spawned weights (0 disables discretization) |
| `fciqmc_initiator` | initiator weight threshold (0 disables the initiator approximation) |
| `fciqmc_equilibration` / `fciqmc_steps` | steps discarded before sampling / steps sampled |
| `fciqmc_spawn_attempts` | spawn draws per selected parent per step (all occupied determinants by default) |
| `fciqmc_sample_low_weight_parents` | experimental, default `false`. Below the spawn granularity, select a parent for all its draws with probability `abs(weight) / granularity` and compensate its spawn weight. Zero granularity disables this sampling. |
| `fciqmc_seed` | RNG seed; fixed-seed runs are bitwise reproducible |

### Coupled cluster — RCCSDT, RCCSDTQ, and UCC on small systems

<p align="justify">
Enable restricted CCSDT by setting <code>correlation ccsdt</code> on a converged RHF reference. The solver automatically picks the determinant-space prototype for tiny systems (≤12 spin orbitals and ≤1200 determinants) and the tensor production backend for larger ones. After convergence the CCSD reference correlation energy, the CCSDT correlation increment, and the total CCSDT energy are printed together.
</p>

```
%begin_control
    basis       sto-3g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type    rhf
    correlation ccsdt
    use_diis    .true.
    diis_dim    8
    engine      os
%end_scf

%begin_geom
    coord_type  cartesian
    coord_units angstrom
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

#### Forcing a specific RCCSDT backend

<p align="justify">
The automatic dispatch can be overridden in `%begin_scf` with the `rccsdt_backend` keyword:
</p>

| Value | Backend |
|---|---|
| `auto` | Default size-based selection |
| `determinant` | Teaching-oriented determinant-space solver (small systems only) |
| `tensor` | Dense tensor production backend (dressed-intermediate CCSD + staged T3 updates) |
| `optimized` | Tensor-optimized backend consuming ccgen-generated rank-3 kernels through the arbitrary-order harness |

```
%begin_scf
    scf_type        rhf
    correlation     ccsdt
    rccsdt_backend  optimized
%end_scf
```

#### RCCSDTQ and arbitrary-order UCC

<p align="justify">
Beyond RCCSDT, <code>correlation ccsdtq</code> (aliases <code>cc4</code>, <code>ccsdt_gen</code>) routes through the ccgen-generated arbitrary-order RCC solver — the same generator, bridge, and runtime machinery, extended to rank 4 rather than a separately hand-written solver. On the same reference this reproduces exact FCI to all ten printed digits on small closed-shell systems.
</p>

<p align="justify">
Unrestricted generated CC (<code>ucc2</code>/<code>ucc3</code>/<code>ucc4</code>, one residual per stored spin block — <code>aaaa</code>/<code>abab</code>/<code>bbbb</code> — rather than one per rank) is available behind the opt-in <code>-DPLANCK_CC_UCC=ON</code> build flag; the default build carries no UCC translation unit. Validated on B/STO-3G (open-shell doublet, 3α/2β) against three independent references:
</p>

```
ucc2  -24.1892581442   == hand-written UCCSD, exactly
ucc3  -24.1892636163   T3 recovers 80.1% of the UCCSD→FCI gap
ucc4  -24.1892649766   == in-tree FCI, all ten digits
```

<p align="justify">
<code>ucc4 == FCI</code> on an <em>open-shell</em> system is the strongest available UCC gate: CCSDTQ is exact there because T5 is unreachable in a basis with only 2 alpha virtuals for 3 alpha electrons, not because the electron count is small.
</p>

```
%begin_scf
    scf_type    uhf
    correlation ucc4
    ...
%end_scf
```

### Coupled cluster — the Λ equations

<p align="justify">
Coupled cluster is not variational, so densities and properties need the left-hand (Λ) equations. With <code>cc_lambda .true.</code>, a generated RCC or UCC run solves them after T has converged, with T held fixed. The Λ kernels are generated by ccgen from the same T equations, by differentiating the CC Lagrangian, so every rank that has generated T kernels has Λ kernels too.
</p>

```
%begin_scf
    scf_type    rhf
    correlation ccsd_gen
    cc_lambda   .true.
%end_scf
```

```
RCCSD :  Λ converged in 16 iterations, rms(res)=9.927e-11.
RCCSD :  Lambda rms l1 = 4.6799335396e-03
RCCSD :  Lambda rms l2 = 2.4618462137e-02
```

<p align="justify">
For water/6-31G these match the spatial Λ equations solved at PySCF's converged RCCSD amplitudes (regression case <code>water_rccsd_lambda_631g</code>). The unrestricted λ is PySCF's UCCSD λ, unscaled. Setting <code>cc_density .true.</code> (which implies <code>cc_lambda .true.</code>) builds the unrelaxed CC 1-RDM and prints the CC dipole moment and natural orbitals at any generated rank, matching PySCF <code>make_rdm1</code> (<code>docs/CC_LAMBDA_SCOPE.md</code>).
</p>

### Symbolic CC equation generation — `ccgen`

<p align="justify">
The <code>python/ccgen/</code> package derives spin-orbital coupled-cluster residual equations at arbitrary truncation order (CCD, CCSD, CCSDT, CCSDTQ, CC5, CC6) from the normal-ordered Hamiltonian, applies optional algebraic optimizations, and emits production code in several formats. See <code>python/README.md</code> for the full reference.
</p>

Install locally:

```bash
cd python
pip install -e .
```

Quick examples:

```bash
# Human-readable CCSD equations
python generate_ccsdt_cpp.py ccsd --pretty

# NumPy einsum form with opt_einsum contraction paths
python generate_ccsdt_cpp.py ccsd --einsum --opt-einsum

# Tiled + OpenMP C++ output with denominator collection
python generate_ccsdt_cpp.py ccsd --tiled --collect-denominators

# Planck-specific tensor kernels targeting src/post_hf/cc/ infrastructure
python generate_ccsdt_cpp.py ccsdt --planck

# Generate Planck-compatible .cpp kernel files
python generate_planck_cc_kernels.py --output-dir build/ --methods ccsd ccsdt
```

Programmatic API:

```python
from ccgen import generate_cc_equations
from ccgen.generate import print_equations, print_cpp_planck

# Apply algebraic optimizations at generation time
eqs = generate_cc_equations(
    "ccsd",
    collect_denominators=True,
    permutation_grouping=True,
)

print(print_equations("ccsd"))
print(print_cpp_planck("ccsdt", include_intermediates=True))
```

#### Contraction-path factorization — deriving the dressed operators

<p align="justify">
<code>ccgen.optimization.factorize</code> re-associates each residual contraction
into the binary tree that minimizes the FLOP exponent, and in the same step
<em>derives</em> the dressed operators as the reused sub-contractions those trees
expose — no hand-seeding per rank. Over the diagram-generated, canonical-Fock
residuals it (1) lowers the peak exponent on every multi-factor <code>Tₙ·V</code>
term (e.g. <code>t2·t3·v</code> from <code>o⁵v⁵</code> to <code>o⁴v³</code>,
<code>t2·t4·v</code> from <code>o⁶v⁶</code> to <code>o⁵v⁴</code>), (2) classifies
each intermediate as a reuse of a CCSD operator or a newly-derived one, and
(3) ranks operators by <em>savings</em> = (uses−1)·build-flops rather than raw
frequency. The result is a rank-locality theorem: each excitation rank reuses
every lower-rank operator verbatim and adds only its own <code>V·Tₙ</code>
family. See <code>docs/CCGEN_HIGHER_OPERATOR_REUSE.md</code> for the theorem,
proofs, and measured tables.
</p>

### Cross-basis restart — STO-3G → 6-31G

<p align="justify">
Run STO-3G first (saves `mol.hfchk`), then change the basis and add `guess read`:
</p>

```
%begin_control
    basis       6-31g       # changed from sto-3g
    calculation energy
    verbosity   normal
    basis_type  cartesian
%end_control

%begin_scf
    scf_type    rhf
    use_diis    .true.
    engine      os
    guess       read        # reads mol.hfchk, projects density into 6-31G
%end_scf
...
```

### Output

<p align="justify">
The program prints a structured log to standard output. Key sections:
</p>

<div align="justify">

- **Input Parsing** — confirms input was read successfully
- **Symmetry Detection** — detected point group
- **Basis Construction** — number of shells and contracted functions
- **1e Integrals** — overlap, kinetic, nuclear attraction
- **2e Integrals** — ERI tensor size and build status (conventional mode only)
- **SCF Iterations** — energy, ΔE, RMS(ΔP), Max(ΔP), DIIS error, wall time per iteration
- **MO Energies** — orbital energies in Hartree with HOMO/LUMO labels and irrep labels when symmetry is enabled
- **⟨S²⟩ / ⟨S⟩** — spin contamination diagnostics (UHF only)
- **Converged Energy** — total energy in Hartree, eV, and kcal/mol; MP2 correlation and corrected total if post-HF enabled
- **Dipole Moment** — printed automatically after a converged SCF/KS solution; includes the electronic, nuclear, and total `X`, `Y`, `Z` components in atomic units, plus the total vector norm in atomic units and Debye
- **Quadrupole Moment** — printed automatically after the dipole block; includes electronic, nuclear, and total components of the traceless Cartesian tensor (`XX`, `XY`, `XZ`, `YY`, `YZ`, `ZZ`) in atomic units
- **Mulliken Population Analysis** — printed when `print_populations true` or verbosity is `verbose`/`debug`; shows AO gross populations, net atomic charges, and spin populations (UHF/ROHF)
- **ESP / RESP Charges** — printed when `%begin_esp` requests a grid; one row per atom with the fitted charge in e, the exact total, the grid point count, and the fit RRMS/RMS. RESP runs additionally report the restraint iteration count and warn if it did not converge. With explicit `point` lines instead of a grid, prints the potential in atomic units at each point. Emitted by both binaries. Under `%begin_pcm` a warning states that the fit is to the solute potential with the reaction field excluded, so the printed quantity is never ambiguous
- **RMP2 Natural Orbitals** — occupation numbers and natural orbital coefficients printed after single-point RMP2
- **Nuclear Gradient** — printed when `calculation gradient` or `calculation geomopt`; one row per atom showing ∂E/∂x, ∂E/∂y, ∂E/∂z in Ha/Bohr, followed by max and RMS norms. Supported analytic gradients include RHF, UHF, ROHF, RMP2, UMP2, RI-MP2, single-state CASSCF, RKS, UKS (including meta-GGA, VV10, and global double hybrids), RI-JK, C-PCM, ECP, and D3/D4.
- **IC System** — when `opt_coords internal`, logs the count of stretches, bends, and torsions in the redundant GIC set
- **Opt Step N** — per-step log line: energy, max Cartesian gradient, and RMS IC gradient (IC mode) or RMS Cartesian gradient (Cartesian mode)
- **Optimized Geometry** — final Cartesian coordinates in Bohr after convergence
- **Vibrational Frequencies** — when `calculation freq`: molecule type (linear/non-linear), number of T+R modes removed, n_vib vibrational frequencies in cm⁻¹ (negative = imaginary), IR intensities, optional Raman activities/depolarization ratios, and zero-point energy in Eh and kcal/mol
- **Wall Time** — total elapsed time

</div>

<p align="justify">
For `planck-dft` runs, the log additionally includes:
</p>

<div align="justify">

- **Theory / Reference** — `Kohn-Sham DFT` and `RKS` or `UKS`
- **DFT Grid** — selected grid preset name
- **Exchange / Correlation** — functional names resolved at startup
- **Grid Summary** — per-atom point count table (when `print_grid_summary .true.`): atom index, element, atomic number, number of grid points
- **Integrated Electrons** — electron count from numerical density integration
- **XC Energy** — exchange-correlation energy contribution in Hartree
- **DFT Energy** — total Kohn-Sham energy in Hartree
- **Dipole / Quadrupole Moments** — same post-SCF multipole report as for HF

</div>

### Section: `%begin_control` (additional keywords)

| Keyword | Type | Default | Description |
|---|---|---|---|
| `grad_tol` | float | `3e-4` | Geometry optimization convergence threshold: maximum Cartesian gradient component in Ha/Bohr |
| `max_geomopt_iter` | int | `50` | Maximum number of geometry optimization steps |
| `hessian_step` | float | `5e-3` | Finite-difference step size in Bohr for the semi-numerical Hessian |

### Build Options

| CMake variable | Default | Description |
|---|---|---|
| `USE_OPENMP` | `ON` | Enable OpenMP parallelism for integral loops (applies to both `hartree-fock` and `planck-dft`) |
| `BUILD_TOOLS` | `ON` | Build utility tools (`chkdump` checkpoint formatter) |
| `CMAKE_INSTALL_PREFIX` | `./install` | Installation prefix |

<p align="justify">
Both executables (`hartree-fock` and `planck-dft`) are built and installed by default. `planck-dft` requires libxc, which is fetched and compiled automatically as an ExternalProject during the first build.
</p>

### Utility Tools

### `chkdump`

<p align="justify">
Converts a binary `.hfchk` checkpoint file to formatted human-readable text:
</p>

```bash
./build/chkdump mol.hfchk            # → stdout
./build/chkdump mol.hfchk mol.txt    # → file
```

<p align="justify">
Output includes: format version, SCF type, convergence status, total energy, nuclear repulsion, geometry (with element symbols), MO energies with HOMO/LUMO labels, overlap matrix, core Hamiltonian, density matrix, Fock matrix, and MO coefficients.
</p>

<p align="justify">
For CASSCF checkpoints, `chkdump` additionally writes the converged active orbitals and generates a Gaussian CUBE file for each active orbital, allowing direct visualization of the active-space wavefunctions in external molecular visualization tools (e.g. VESTA, VMD, Avogadro):
</p>

```bash
./build/chkdump mol.hfchk --density                  # total electron density cube
./build/chkdump mol.hfchk --spin-density             # spin density (alpha - beta) cube (UHF/ROHF)
./build/chkdump mol.hfchk --mo 5 [--spin alpha|beta] # canonical MO cube
./build/chkdump mol.hfchk --natural 1                # correlated natural orbital cube (v9+)
./build/chkdump mol.hfchk --casscf-active            # writes mol_casscf_active_<i>_mo<k>.cube for each active orbital
```

<p align="justify">
Disable with `-DBUILD_TOOLS=OFF`.
</p>

### Interactive Workbench Visualizer

<p align="justify">
Planck ships an offline, GaussView/Avogadro-inspired local web workbench in `visualizer/` built on the Python 3 standard library and vendored Three.js r170 (no `pip install`, no Node/npm build step, and no CDN/internet access required).
</p>

**Prerequisites & build**

- Python 3.10+ (standard library only; no third-party Python packages needed).
- To enable on-demand 3D orbital/density/spin-density surfaces and the built-in local job runner, build the C++ binaries first:

```bash
cmake --build build --target hartree-fock planck-dft chkdump --parallel 4
```

**Launching**

```bash
# Open the current directory in the Workspace Browser (opens http://127.0.0.1:5050)
python3 -m visualizer

# Preload one or more run files (.json, .hfchk, .log, .cube, .xyz)
python3 -m visualizer path/to/water.json

# Custom port or headless launch
python3 -m visualizer --port 8050 --no-browser
```

**Key workflows**

- **Artifact-first loading:** Opening any `.json`, `.hfchk`, `.log`, `.cube`, or `.xyz` file (via CLI, the left-hand **Workspace Browser**, file picker, or drag-and-drop) automatically bundles sibling files sharing the same stem. Close individual runs with **✕** or clear all open runs with **Clear**.
- **3D Molecular Viewport:** Switch between *Ball & Stick*, *Sticks*, *Spacefill*, and *Wireframe* styles (full periodic table `Z = 1..118`, ECP atom halos, ghost atoms, H-bonds, and multi-order Mayer bond cylinders). Toggle atom labels, 3D Dipole/Force/Normal-mode vectors, diverging 3D charge coloring (from Mulliken/Löwdin/ESP/RESP charges), Dark/Light publication themes, interactive **Measure** mode (click 2/3/4 atoms for distance, angle, dihedral), and PNG / XYZ export.
- **Volumetric Isosurfaces:** Generate and render Canonical MOs (`α`/`β`), CASSCF MOs, Natural Orbitals (v9 `.hfchk`), Total Electron Density, and Spin Density (`α − β`) on demand via `chkdump`, or drop any external Gaussian `.cube` file directly onto the window. Adjust isovalue, opacity, and wireframe mesh interactively in the browser.
- **Interactive Plots:** Context-aware HiDPI plots for **SCF Convergence**, **MO Energy Diagram** (click any MO level to render its 3D isosurface), **IR & Raman Spectra** (live FWHM broadening; click any peak to animate the normal mode in 3D), **UV-Vis / TDDFT**, **GeomOpt Trajectory**, **IRC Reaction Path** (click/scrub frames + **⬇ Traj XYZ** multi-frame export), and **CASSCF / Natural Occupations**. Every plot includes a **📷 Plot PNG** export button.
- **Side-by-Side Comparison:** Pin a second loaded run (**Pin B**) and click **⇄ Compare** for camera-synced dual 3D viewports, or toggle **◎ Kabsch Overlay** to superimpose both geometries with live RMSD (Å) and ΔE (kcal/mol, kJ/mol) readouts.
- **Geometry Editor, `.hfinp` Generator & Local Runner:** Click **▶ Setup & Run** to edit atom elements/coordinates, set exact bond lengths, bond angles, or dihedrals (with Undo/Redo and **👁 3D** preview), generate/download `.hfinp` files, and launch `hartree-fock` or `planck-dft` locally with live log streaming and automatic loading upon completion.

**Running the visualizer tests**

```bash
python3 -m unittest discover -s visualizer/tests -v
```
