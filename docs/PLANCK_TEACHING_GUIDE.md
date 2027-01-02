# Planck Teaching Guide

A complete theory-to-code walkthrough of the Planck quantum chemistry program.
Intended for students learning Hartree-Fock and post-HF methods, contributors
reading the source, and researchers auditing the implementation.

## 1. What Planck Is

Planck is a compact electronic structure program built around Gaussian-basis
self-consistent field theory. It implements:

- Restricted, unrestricted, and restricted open-shell Hartree-Fock (RHF/UHF/ROHF) with DIIS acceleration and optional second-order SCF (augmented-Hessian orbital step) for RHF, UHF, ROHF, RKS, and UKS
- Kohn-Sham DFT (RKS/UKS) with LDA, GGA, meta-GGA, hybrid, range-separated-hybrid, and double-hybrid exchange-correlation functionals via libxc
- Obara-Saika, Head-Gordon-Pople, Rys-quadrature, and calibrated `Auto` two-electron integral engines
- Cartesian and real spherical-harmonic Gaussian basis functions
- Conventional (stored ERI tensor) and direct (on-the-fly Fock build) SCF
- Point-group detection, symmetry-adapted orbitals, and MO irrep labeling
- RMP2 and UMP2 correlation energies with RMP2 natural orbital analysis
- Density-fitted (RI) integrals: RI-MP2 energies and gradients, an RI-JK Fock builder, and RI-routed CASSCF/FCI
- RCCSD for canonical closed-shell RHF references
- Small-system determinant-space teaching prototypes for RCCSDT, UCCSD, and UCCSDT
- Coupled-cluster kernels **generated at build time** by `ccgen`, to arbitrary
  excitation rank: restricted (ranks 2-6, `ccsd_gen` … `ccsdtqph_gen`)
  and, opt-in, unrestricted (`uccsd_gen` … `uccsdtqph_gen`). Optionally dressed and OpenMP-threaded
- Analytic RHF, UHF, ROHF, RKS, UKS, RMP2, and UMP2 nuclear gradients
- Analytic RMP2 nuclear gradients include Z-vector / CPHF relaxation
- Analytic restricted and unrestricted global-double-hybrid gradients include KS
  Z-vector relaxation and the complete LDA/GGA XC geometry response
- Geometry optimization in Cartesian and internal coordinates, transition-state search (`tsopt`), and IRC (`irc`/`tsirc`)
- Analytic (RHF, UHF, ROHF, RKS, UKS; default `hessian auto`) and semi-numerical Hessians and harmonic vibrational analysis
- CASSCF and RASSCF active-space multiconfigurational SCF, and full CI
- Binary checkpoint save/restart with cross-basis Löwdin projection
- A memory-direct Fock build that never allocates the \(n_b^4\) ERI tensor, shared by all four integral engines
- Optional MPI distribution of the direct-SCF Fock build

### The three binaries

| Binary | Entry point | Purpose |
|---|---|---|
| `hartree-fock` | `src/driver.cpp` → `HartreeFock::Driver::run` (`src/hf_driver.cpp`) | HF, post-HF, gradients, geomopt, frequencies |
| `planck-dft` | `src/dft/main.cpp` → `DFT::Driver::run` (`src/dft/driver.cpp`) | Kohn-Sham DFT and TD-DFT |
| `planck-mpi` | `src/mpi/main.cpp` | Unified MPI front end; dispatches to *either* of the above based on `Calculator::is_dft_run()`. Built only with `-DBUILD_MPI=ON` |

All three share the same compute layer. The central data object is
`HartreeFock::Calculator` in `src/base/types.h`, which carries all options,
molecular data, basis data, SCF state, and results, and is common to every
pipeline. The MPI surface is confined to `src/base/mpi_env.h`, which compiles to
no-ops in the two serial binaries — so the integral and SCF kernels carry
identical source in all three, with no runtime cost off the MPI path.

A Python front end (`python/planck.py`) drives either serial binary and returns
results as a dict, parsed from the binary's `--json` dump rather than scraped
from the human-readable log.

## 2. Architecture Overview

### Data Flow

```
Input file (.hfinp)
  → parse (src/io/io.cpp)
  → Molecule + options in Calculator
  → coordinate conversion + symmetry detection (src/symmetry/)
  → GBS basis reading + normalization (src/basis/)
  → shell-pair construction (src/integrals/shellpair.cpp)
  → one-electron integrals S, T, V (src/integrals/os.cpp)
  → optional SAO basis construction (src/symmetry/mo_symmetry.cpp)
  → SCF loop (src/scf/scf.cpp)
       ├── conventional:  build the full ERI tensor once, reuse it
       ├── direct:        G = G_prev + G(P − P_prev) each iteration, memory-direct — each
       │                  quartet is contracted straight into F and the nb^4
       │                  tensor is never allocated (src/integrals/fused_fock.h)
       └── RI:            fitted 3-center factors instead of 4-center ERIs
                          (src/post_hf/ri/ri_eri.cpp)
  → post-HF: MP2, coupled cluster, FCI, or CASSCF (src/post_hf/)
  → gradient (src/gradient/)
  → geometry optimization (src/opt/)
  → frequency analysis (src/freq/)
  → checkpoint write (src/io/checkpoint.cpp)
```

One part of this is not in the repository. **The coupled-cluster kernels above
rank 3 are generated at build time**, not written by hand:

```
CMake configure
  → ccgen (python/ccgen/) derives the CC equations symbolically
  → emits C++ into build/generated/cc/*_planck_generated.cpp
  → those are #include'd by src/post_hf/cc/generated_kernel_registry.cpp
  → compiled into hartree-fock like any other source
```

So `grep`ping `src/` for a quadruples residual finds nothing: it is emitted by
`python/ccgen/emit/planck_tensor_cpp.py` during the build. §16 covers which
methods come from where; `docs/CCGEN_TEACHING_GUIDE.md` covers the generator
itself.

### Directory Summary

| Directory | Contents |
|---|---|
| `src/base` | `types.h` (all structs/enums/Calculator), `tables.h`, `basis.h`, `mpi_env.h` (the whole MPI surface) |
| `src/io` | input parsing, checkpoint I/O, logging, FCIDUMP export, JSON results |
| `src/basis` | GBS file reading, primitive normalization, contraction, cart→spherical transform, RI auxiliary-basis loading |
| `src/integrals` | shell pairs, Obara-Saika OS engine, Head-Gordon-Pople (HGP) engine, Rys quadrature engine, and the shared memory-direct fused Fock loop (`fused_fock.h`, `fock_accumulate.h`) |
| `src/scf` | orthogonalizer, initial guess (H\(_{core}\)/SAD), RHF/UHF/ROHF SCF loops, DIIS, stability analysis |
| `src/symmetry` | libmsym wrapper, SAO basis, MO labeling, integral sym ops, full point-group ERI reduction |
| `src/post_hf` | MP2 energy/gradient, RCCSD/UCCSD/RCCSDT/UCCSDT/RCCSDTQ, FCI, FCIQMC, CASSCF/RASSCF, AO→MO transforms, CPHF |
| `src/post_hf/ci` | the shared CI engine (determinant strings, sigma build, Davidson, RDMs, FCIQMC) used by FCI, FCIQMC, and CASSCF |
| `src/post_hf/ri` | density fitting: 2c/3c integrals, metric factorization, fitted factors, RI-JK, RI derivative integrals and gradient |
| `src/gradient` | analytic RHF, UHF, ROHF, RMP2, and UMP2 gradients |
| `src/opt` | L-BFGS/BFGS optimizer, internal coordinates, constraints, transition-state search (P-RFO), IRC |
| `src/freq` | analytic (RHF/UHF/ROHF/RKS/UKS) and semi-numerical Hessians, vibrational analysis |
| `src/solvation` | C-PCM cavity, influence matrix, reaction-field operator (shared by HF and DFT) |
| `src/bsse` | ghost atoms and the counterpoise driver |
| `src/populations` | Mulliken, Löwdin, Mayer bond orders, ESP/RESP charges, static/dynamic polarizability |
| `src/dft` | Kohn-Sham DFT pipeline: molecular grid, AO evaluation, XC matrix, analytic KS gradients, TD-DFT, KS driver |
| `src/dft/base` | grid construction headers: radial (Treutler-Ahlrichs), angular (Lebedev), Becke partition, libxc wrapper |
| `src/mpi` | the `planck-mpi` unified front end |
| `python/` | the Python front end (`planck.py`) and `ccgen`, the CC equation generator |
| `build/generated/cc/` | **not in the repository** — the CC kernels ccgen emits at build time, compiled into the binary via `src/post_hf/cc/generated_kernel_registry.cpp` |

## 3. Core Data Structures

### `Molecule`

Holds atomic numbers, charge, multiplicity, and three coordinate
representations that are easy to confuse:

- `coordinates` — user-input geometry in Angstrom
- `_coordinates` — same in Bohr, set by `prepare_coordinates()`
- `standard` — symmetry-standard orientation in Angstrom (set by `detectSymmetry()`)
- `_standard` — symmetry-standard orientation in Bohr (used by all integrals)

Basis centers and the nuclear repulsion sum both use `_standard`. Moving
a geometry (e.g. in a geometry optimization step) must update `_standard`.

### `Shell` and `ContractedView`

`Shell` stores the angular momentum type (`ShellType::S/P/D/F/G/H/I`, up to \(L = 6\)), center
position in Bohr, atom index, primitive exponents, contracted coefficients (with
the contracted norm \(N_c\) pre-folded in), and per-primitive normalizations.

`ContractedView` is a lightweight reference into one Cartesian component of one
shell: it holds a pointer to its parent `Shell`, the Cartesian exponent triple
\((l_x, l_y, l_z)\), its global AO index `_index`, and a component norm factor.
The `shell_pairs` array is a flat list of all unique `(ContractedView_i,
ContractedView_j)` pairs with \(i \le j\), one entry per unique AO pair.

### `ShellPair`

Precomputed data for one pair of contracted AOs:

- `R = A - B`, `R2 = |R|^2`
- a `primitive_pairs` vector, one entry per \((\alpha_i, \beta_j)\) combination
- each `PrimitivePair` stores combined exponent \(\zeta = \alpha + \beta\),
  the Gaussian product center \(\mathbf P\), displacements \(\mathbf{PA}\) and
  \(\mathbf{PB}\), prefactor, and contracted coefficient product

The Gaussian product theorem guarantees that the product of two Gaussians on
different centers is a Gaussian on their weighted center, so precomputing these
quantities once is a large speedup.

### `Calculator`

The top-level object. Owns everything: options structs
(`OptionsSCF`, `OptionsBasis`, `OptionsGeometry`, `OptionsIntegral`,
`OptionsOutput`, `OptionsDFT`, `OptionsSolvation`, `OptionsBSSE`, `OptionsESP`,
`OptionsActiveSpace`, `OptionsFCIQMC`, `OptionsMP2`), `Molecule`, `Basis`,
`InfoSCF` (`_info`, which wraps `DataSCF`), all integral matrices (`_overlap`,
`_hcore`, `_eri`), published results (`Calculator::Results _results` holding
energies, gradient, Hessian, and post-HF summaries), SAO data, integral
symmetry ops (`_group_operations`), and active-space results.

`OptionsDFT` holds the DFT-specific settings: `_grid` (grid quality enum),
`_exchange` and `_correlation` (XC functional enums), optional raw libxc integer
IDs (`_exchange_id`, `_correlation_id`), and boolean flags for SAO blocking,
grid printing, and checkpoint saving.

### FCIDUMP as an Interchange Format

One important idea in quantum chemistry software is that the expensive part is
often not the many-body solver itself, but the preparation of a good
molecular-orbital Hamiltonian:

- choose a basis,
- solve SCF,
- transform the one- and two-electron integrals from AO basis to MO basis,
- package the Hamiltonian in a form another program can read.

`FCIDUMP` is the standard text format for that last step. Historically it comes
from the MOLPRO ecosystem, but in practice it has become the common interchange
format for external determinant-based solvers such as FCI, selected CI, DMRG,
and FCIQMC codes. The main conceptual point is:

> An FCIDUMP file does not store a wavefunction. It stores the second-quantized
> electronic Hamiltonian in a chosen orthonormal spatial-orbital basis.

In that basis, the nonrelativistic electronic Hamiltonian is

\[
\hat H = E_{nuc}
+ \sum_{ij} h_{ij}\, a_i^\dagger a_j
+ \frac{1}{2}\sum_{ijkl} (ij|kl)\,
  a_i^\dagger a_k^\dagger a_l a_j
\]

where:

- \(E_{nuc}\) is the scalar nuclear repulsion energy,
- \(h_{ij}\) are the one-electron matrix elements in the MO basis,
- \((ij|kl)\) are the two-electron repulsion integrals in chemists' notation.

That is exactly the information an exact diagonalizer or approximate CI-style
solver needs. So an FCIDUMP lets one program do the SCF + integral work and a
different program do the many-electron solve.

In Planck, the exporter lives in `src/io/fcidump.{h,cpp}`. After a converged
SCF, it writes:

- an `&FCI` header with `NORB`, `NELEC`, `MS2`, `ORBSYM`, and `ISYM`,
- the unique MO-basis two-electron integrals,
- the unique MO-basis one-electron integrals,
- the nuclear repulsion energy as the final scalar record.

The body uses the standard FCIDUMP convention:

- two-electron entries are written as `value  i  j  k  l`,
- one-electron entries are marked by `k=l=0`,
- the scalar constant term is marked by `i=j=k=l=0`,
- orbital indices are 1-based.

Planck writes only the symmetry-unique subset of the two-electron tensor, using
the usual 8-fold permutation symmetry of a real restricted Hamiltonian. A
reader reconstructs the rest from those symmetry relations.

There are two practical restrictions worth remembering:

1. Planck currently exports only converged **RHF** and **ROHF** references.
   This is because the standard FCIDUMP layout assumes one common set of
   spatial orbitals for both spins. UHF would need an unrestricted extension
   that many downstream programs do not read.
2. The file is an MO-basis Hamiltonian, so its contents depend on the orbital
   basis chosen by the SCF reference. Different canonical orbital sets can lead
   to different matrix elements, even though an exact FCI energy from that
   Hamiltonian is invariant to rotations within the occupied or virtual spaces.

When symmetry is available, Planck also fills the `ORBSYM` field using the
standard MOLPRO/PySCF integer numbering for supported Abelian point groups.
When the point group is unsupported or non-Abelian, it safely falls back to all
ones, which means "treat every orbital as totally symmetric."

To request a dump in an input file, set the `fcidump` keyword to an output path.
The driver performs the export immediately after SCF convergence, even if no
in-house post-HF method is requested. Conceptually, that makes FCIDUMP a bridge
from Planck's SCF/integral machinery to the broader ecosystem of external
correlated solvers.

**With an ECP, an FCIDUMP describes the valence-only problem.** h\(_{pq}\) is
built from \(\mathbf H_\text{core}\), which already contains the ECP operator;
NELEC counts valence electrons (\(Z - n_\text{core}\) per atom) and ECORE is
the nuclear repulsion between those reduced charges. Nothing in the format
says a core was removed, and nothing a reader computes needs to know: the file
is a complete Hamiltonian for 26 electrons in HI/def2-SVP, and PySCF solving
it reproduces the ECP RHF energy to 2e-12.

---

## 4. Gaussian Basis Functions

### Primitive Gaussians

A primitive Cartesian Gaussian centered at \(\mathbf A\) is:

\[
g(\mathbf r; \alpha, \mathbf A, l_x, l_y, l_z)
= (x - A_x)^{l_x}(y - A_y)^{l_y}(z - A_z)^{l_z}
  e^{-\alpha |\mathbf r - \mathbf A|^2}
\]

The total angular momentum is \(L = l_x + l_y + l_z\). For \(L=0\) there is
one s-type function; for \(L=1\) there are three p-type functions
(\(l_x l_y l_z = 100, 010, 001\)); for \(L=2\) there are six Cartesian
d-type functions, and so on. The integral engine works entirely in this
Cartesian basis. Calculations may also be run in a real spherical-harmonic
basis (\(2L+1\) functions per shell), which is obtained from the Cartesian
integrals by a fixed linear transform — see "Spherical Harmonic Basis
Functions" below.

### Contracted Gaussians

Real basis sets contract primitives into shells. A contracted basis function is:

\[
\chi_\mu(\mathbf r) = N_c \sum_{p=1}^{K} d_p \, N_p \,
  (x-A_x)^{l_x}(y-A_y)^{l_y}(z-A_z)^{l_z}
  e^{-\alpha_p |\mathbf r - \mathbf A|^2}
\]

where \(d_p\) are contraction coefficients, \(N_p\) is the primitive
normalization, and \(N_c\) is the contracted normalization that ensures
\(\langle \chi_\mu | \chi_\mu \rangle = 1\) for the unit-double-factorial
component (where \((2l_x-1)!!(2l_y-1)!!(2l_z-1)!! = 1\), e.g. \(s\), \(p\),
\(d_{xy}\), \(f_{xyz}\)).

**Practical note**: many Gaussian-basis implementations fold \(N_c\) into the
contraction coefficients during basis-set setup, so later integral code only
needs the primitive normalization \(N_p\) and the already-normalized contracted
coefficients.

### Redundant Primitives and the Optimized General Contraction

Correlation-consistent sets are published with redundant primitives. Water
cc-pVDZ from the Basis Set Exchange lists hydrogen as

```
S    4    13.01  1.962  0.4446  0.1220     (contracted)
S    1    0.1220                            (uncontracted)
P    1    0.727
```

The outermost exponent, 0.1220, appears twice: once inside the contraction
and once as its own shell. The second copy lets the variational calculation
reshape the valence region, but it also means the first copy adds nothing to
the space the basis spans. Call the contraction \(\chi = \sum_p d_p g_p\) and
the free shell \(g_u\), with \(\alpha_u\) equal to one of the \(\alpha_p\).
Then \(\chi' = \chi - d_u g_u\) is a linear combination of functions already
in the basis, and \(\{\chi', g_u\}\) spans exactly what \(\{\chi, g_u\}\) did.
The same holds component by component for \(L > 0\), since both shells carry
the same Cartesian components.

So the redundant primitive can be **dropped from the contraction**: delete
its line and renormalize. Every quantity that is invariant to a change of
basis within the same span is unchanged: SCF, MP2, CC and CI energies,
densities in real space, gradients. What does change is anything that labels
or partitions by individual basis function: MO coefficients, and Mulliken,
Löwdin and Mayer analyses, because \(\chi'\) is a different function from
\(\chi\).

This is the *optimized general contraction* (Hashimoto, Hirao and Tatewaki,
1995). PySCF ships its cc-pVXZ files in this form. It matters for cost
because integral work scales with the number of primitive quartets, i.e.
with the fourth power of the primitive counts on the shells involved:

| water, per molecule | primitives as published | after dropping |
|---|---|---|
| cc-pVDZ | 28 (O s 9+9, O p 4, H s 4) | 24 (8+8, 3, 3) |
| cc-pVTZ | 42 | 34 |

Planck's reader applies it to every orbital basis it loads
(`drop_redundant_primitives`, `src/basis/gaussian.cpp`). A primitive is
dropped from a contracted shell when an uncontracted shell of the same L on
the same element has the same exponent. A contraction is never emptied, and
Pople sets, which carry no such duplicates, come through unchanged. On water
chains the direct Fock build becomes 2.1–2.3× faster in cc-pVDZ and
1.5–1.8× in cc-pVTZ, with SCF energies equal within the convergence
tolerance (`docs/ERI_KERNEL_VS_LIBCINT.md`).

The lesson in the measurement is the one worth keeping: before optimizing
how an integral is computed, count how many are being computed. Each kernel
change in this guide (closed forms, block kernels, lanes, batched Boys calls)
was worth well under 2× on its own; the largest remaining cc-pVXZ gap to
PySCF was in the basis file.

### Normalization of a Primitive

For a Cartesian Gaussian with angular momentum \((l_x, l_y, l_z)\) and exponent \(\alpha\):

\[
N_p = \left(\frac{2\alpha}{\pi}\right)^{3/4}
\left(\frac{(4\alpha)^L}{(2l_x-1)!!(2l_y-1)!!(2l_z-1)!!}\right)^{1/2}
\]

The contracted norm \(N_c\) (`contracted_normalization` in `src/basis/basis.cpp`)
is determined in the unit-double-factorial convention
(\((2l_x-1)!!(2l_y-1)!!(2l_z-1)!! = 1\)). Each `ContractedView` stores a
`_component_norm` factor equal to \(1/\sqrt{(2l_x-1)!!(2l_y-1)!!(2l_z-1)!!}\)
which handles the \((l_x,l_y,l_z)\)-dependent part of \(N_p\) at the AO level.

---

## 5. Hartree-Fock Theory

### The Variational Principle

HF approximates the ground state \(|\Psi\rangle\) as a single Slater
determinant built from \(N\) molecular spin-orbitals:

\[
|\Psi_{HF}\rangle = |\phi_1 \phi_2 \cdots \phi_N\rangle
\]

The HF energy is:

\[
E_{HF} = \langle \Psi_{HF} | \hat H | \Psi_{HF} \rangle
= \sum_i h_{ii} + \frac{1}{2}\sum_{ij}(J_{ij} - K_{ij})
\]

where \(h_{ii}\) are core one-electron energies, \(J_{ij}\) are Coulomb
integrals, and \(K_{ij}\) are exchange integrals.

### Roothaan Equations (RHF)

Expanding spatial MOs in the AO basis \(\chi_\mu\):

\[
\phi_i(\mathbf r) = \sum_\mu C_{\mu i}\, \chi_\mu(\mathbf r)
\]

and applying the variational condition yields the Roothaan matrix eigenvalue problem:

\[
\mathbf F \mathbf C = \mathbf S \mathbf C \boldsymbol\varepsilon
\]

where \(\mathbf S\) is the AO overlap matrix, \(\mathbf C\) contains MO
coefficients (columns = MOs), and \(\boldsymbol\varepsilon\) contains orbital
energies.

The **Fock matrix** is:

\[
F_{\mu\nu} = H_{\mu\nu}^{core} + G_{\mu\nu}
\]

The core Hamiltonian is:

\[
H_{\mu\nu}^{core} = T_{\mu\nu} + V_{\mu\nu}
\]

The two-electron contribution for closed-shell RHF is:

\[
G_{\mu\nu} = \sum_{\lambda\sigma} P_{\lambda\sigma}
\left[(\mu\nu|\lambda\sigma) - \frac{1}{2}(\mu\lambda|\nu\sigma)\right]
\]

The **density matrix** for \(n_{occ}\) doubly-occupied orbitals is:

\[
P_{\mu\nu} = 2\sum_{i=1}^{n_{occ}} C_{\mu i}\, C_{\nu i}
\]

The total RHF energy is:

\[
E_{RHF} = \frac{1}{2}\sum_{\mu\nu} P_{\mu\nu}\left(H_{\mu\nu}^{core} + F_{\mu\nu}\right)
+ E_{nuc}
\]

### Pople-Nesbet Equations (UHF)

For open-shell systems, separate spin-orbital sets are maintained. Defining
\(P^\alpha_{\mu\nu} = \sum_{i \in \alpha} C^\alpha_{\mu i} C^\alpha_{\nu i}\)
and similarly for \(\beta\), the total density is
\(P^T = P^\alpha + P^\beta\). The UHF Fock matrices are:

\[
F^\alpha_{\mu\nu} = H^{core}_{\mu\nu}
+ \sum_{\lambda\sigma}\left[P^T_{\lambda\sigma}(\mu\nu|\lambda\sigma)
- P^\alpha_{\lambda\sigma}(\mu\lambda|\nu\sigma)\right]
\]

\[
F^\beta_{\mu\nu} = H^{core}_{\mu\nu}
+ \sum_{\lambda\sigma}\left[P^T_{\lambda\sigma}(\mu\nu|\lambda\sigma)
- P^\beta_{\lambda\sigma}(\mu\lambda|\nu\sigma)\right]
\]

The UHF energy is:

\[
E_{UHF} = \frac{1}{2}\sum_{\mu\nu}
\left[P^T_{\mu\nu} H^{core}_{\mu\nu}
+ P^\alpha_{\mu\nu} F^\alpha_{\mu\nu}
+ P^\beta_{\mu\nu} F^\beta_{\mu\nu}\right]
+ E_{nuc}
\]

### Restricted Open-Shell Hartree-Fock (ROHF)

ROHF describes open-shell systems (radicals, ground-state triplets, etc.) using a **single set of spatial orbitals** shared by both spin channels.  This is in contrast to UHF, which allows the alpha and beta MO sets to differ.

#### Orbital Space Partition

Given \(N_e\) electrons and multiplicity \(2S+1\), the numbers of alpha and beta electrons are

\[
N_\alpha = \frac{N_e + (2S)}{2}, \qquad N_\beta = \frac{N_e - (2S)}{2}
\]

from which three disjoint orbital subspaces are defined:

| Subspace | Occupation | Count |
|---|---|---|
| Closed (core) \(c\) | 2 (alpha + beta) | \(N_c = N_\beta\) |
| Open (singly occupied) \(o\) | 1 (alpha only) | \(N_o = N_\alpha - N_\beta\) |
| Virtual \(v\) | 0 | \(N_{mo} - N_\alpha\) |

The density matrices for the two spin channels share the same MO coefficients \(C\):

\[
P^\alpha_{\mu\nu} = \sum_{i=1}^{N_\alpha} C_{\mu i} C_{\nu i}, \qquad
P^\beta_{\mu\nu} = \sum_{i=1}^{N_\beta} C_{\mu i} C_{\nu i}
\]

#### Alpha and Beta Fock Matrices

Individual spin-Fock matrices are built exactly as in UHF:

\[
F^\alpha_{\mu\nu} = H_{\mu\nu} + G^\alpha_{\mu\nu}[P^\alpha, P^\beta], \qquad
F^\beta_{\mu\nu}  = H_{\mu\nu} + G^\beta_{\mu\nu}[P^\alpha, P^\beta]
\]

The electronic energy uses the same two-component formula as UHF:

\[
E_{elec} = \tfrac{1}{2}\left[P^\alpha_{\mu\nu}(H_{\mu\nu} + F^\alpha_{\mu\nu}) + P^\beta_{\mu\nu}(H_{\mu\nu} + F^\beta_{\mu\nu})\right]
\]

#### Effective (Canonical) Fock Matrix

A key challenge in ROHF is that the closed, open, and virtual blocks couple differently to \(F^\alpha\) and \(F^\beta\).  The coupling conditions for a stationary ROHF solution are:

\[
\langle c | F^\beta | o \rangle = 0, \quad
\langle c | F^\alpha + F^\beta | v \rangle = 0, \quad
\langle o | F^\alpha | v \rangle = 0
\]

These three conditions cannot in general be satisfied simultaneously by either \(F^\alpha\) or \(F^\beta\) alone.  A standard practical construction is the **Guest–Saunders effective Fock matrix**, which builds a single pseudo-Fock matrix whose diagonalization satisfies the three coupling conditions.

Defining the projectors onto the three subspaces via the density matrices and overlap:

\[
\mathbf P_c = P^\beta S, \qquad
\mathbf P_o = (P^\alpha - P^\beta) S, \qquad
\mathbf P_v = I - P^\alpha S
\]

and the averaged Fock \(F_c = \tfrac{1}{2}(F^\alpha + F^\beta)\), the effective Fock is:

\[
F^{eff} = \mathbf P_c^T F_c \mathbf P_c
         + \mathbf P_o^T F_c \mathbf P_o
         + \mathbf P_v^T F_c \mathbf P_v
         + \mathbf P_o^T F^\beta \mathbf P_c
         + \mathbf P_o^T F^\alpha \mathbf P_v
         + \mathbf P_v^T F_c \mathbf P_c
         + \text{transpose}
\]

The final effective matrix is symmetrized to preserve Hermiticity. Diagonalizing
\(F^{eff}\) yields a common MO set that simultaneously satisfies all three
inter-block coupling conditions.

#### DIIS Error Vector

DIIS is applied to \(F^{eff}\) using the total density \(P^{tot} = P^\alpha + P^\beta\):

\[
\mathbf e = X^T(F^{eff} P^{tot} S - S P^{tot} F^{eff}) X
\]

This is the same Pulay commutator as in RHF but with \(F^{eff}\) replacing the closed-shell Fock and the total (not twice the alpha) density.

#### Open-Shell Orbital Identification

After diagonalizing \(F^{eff}\), the resulting MO energies are those of the pseudo-Fock and may not correctly order the open-shell orbitals relative to closed-shell and virtual ones.  A practical reordering step is therefore applied:

1. Keep the first \(N_c\) eigenvectors (lowest \(F^{eff}\) eigenvalues) as closed orbitals.
2. From the remaining candidates, select the \(N_o\) with the lowest **alpha** Fock diagonal energies \(\langle p | F^\alpha | p \rangle\) — these are the singly-occupied MOs.
3. Sort the remaining virtuals by \(F^{eff}\) eigenvalue.

This ensures that the "open-shell" label follows the physics (alpha spin binding energy) rather than the artificial \(F^{eff}\) pseudo-spectrum.

#### Convergence and Output

Convergence is tested on \(|\Delta E|\) and \(\|\Delta P\|\) identically to UHF.
At convergence the alpha and beta channels share the same spatial-orbital
coefficient matrix \(C\); `run_rohf` discards the effective-Fock eigenvalues
after orbital reordering and stores the spin-specific diagonal Fock expectations
`alpha.mo_energies = diag(C^T F^\alpha C)` and
`beta.mo_energies = diag(C^T F^\beta C)`.

The spin-contamination diagnostic \(\langle S^2 \rangle\) is printed after convergence.  For a pure spin state ROHF always gives exactly \(\langle S^2\rangle = S(S+1)\) — unlike UHF, which can mix higher spin states.

#### Practical limitation

Many correlated and response methods require dedicated ROHF working equations
rather than a simple RHF or UHF reuse, so ROHF often remains a distinct
reference class in electronic-structure programs even when the SCF itself is
well behaved.

---

## 6. SCF Algorithm

### Symmetric Orthogonalization

The AO basis is non-orthogonal (\(\mathbf S \ne \mathbf I\)). To diagonalize
the Fock matrix, it is transformed to an orthonormal basis using:

\[
\mathbf X = \mathbf S^{-1/2}
\]

computed via the eigendecomposition \(\mathbf S = \mathbf U \boldsymbol\sigma \mathbf U^T\):

\[
\mathbf X = \mathbf U\,\mathrm{diag}(\sigma_i^{-1/2})\,\mathbf U^T
\]

The transformed Fock matrix is then:

\[
\mathbf F' = \mathbf X^T \mathbf F \mathbf X
\]

which is a standard symmetric eigenvalue problem \(\mathbf F' \mathbf C' = \mathbf C' \boldsymbol\varepsilon\).
The AO-basis MO coefficients are recovered by:

\[
\mathbf C = \mathbf X \mathbf C'
\]

#### Planck Implementation Note

Planck constructs this orthogonalizer in `build_orthogonalizer`
(`src/scf/scf.cpp`).

### Initial Density Guess

The default initial guess (`SCFGuess::HCore`) diagonalizes the core
Hamiltonian \(\mathbf H^{core} = \mathbf T + \mathbf V\) to produce an initial
set of MO coefficients and a starting density matrix. This corresponds to
completely neglecting electron-electron repulsion in the initial guess.

### SAD Guess

The **superposition of atomic densities** (SAD) guess starts from a simple
physical idea: instead of guessing the molecular density from the one-electron
core Hamiltonian, first solve each atom in isolation, then add those atomic
densities together in the molecular AO basis. This usually produces a more
chemically reasonable starting point for stretched bonds, heteronuclear
systems, and open-shell cases.

The raw block-diagonal sum \(P_{\mathrm{raw}}\) does not generally satisfy
\(\mathrm{Tr}(P_{\mathrm{raw}} S) = N_e\) once the atoms overlap in the
molecule. Rather than projecting \(P_{\mathrm{raw}}\) to an idempotent density
(which is unnecessary — and in the wrong metric if done as
\(S^{-1/2} P_{\mathrm{raw}} S^{-1/2}\); see below), Planck simply scales the
raw density to the exact electron count (`scale_raw_sad` in `src/scf/sad.cpp`):

\[
P = \frac{N_e}{\mathrm{Tr}(P_{\mathrm{raw}} S)}\, P_{\mathrm{raw}}
\]

for RHF, and analogously for the alpha and beta raw densities in open-shell
runs (scaled to \(n_\alpha\) and \(n_\beta\)). The first Fock build and
diagonalization immediately produce an orthonormal set of MOs and an
idempotent density on iteration 1.

This projection step matters because the literal block-summed atomic density is
generally **not idempotent** and does not exactly correspond to a single Slater
determinant in the molecular AO space. The projection turns it into the
nearest proper SCF starting density while preserving the overall electron count
to within the overlap-thresholding tolerance.

#### Planck's SAD Construction

Planck also supports a SAD initial guess through `SCFGuess::SAD`. The
implementation lives in `src/scf/sad.cpp` with the public entry points
declared in `src/scf/sad.h`:

- `compute_sad_guess_rhf(calc)` for closed-shell RHF
- `compute_sad_guess_open_shell(calc, n_alpha, n_beta)` for UHF and ROHF

Planck builds that guess in four stages:

1. **Read one atomic basis per unique element** — `read_gbs_basis_atomic`
   reuses the same GBS file and Cartesian normalization conventions as the full
   molecular calculation.
2. **Run atomic UHF calculations** — for each unique element, `run_atomic_uhf`
   builds an isolated atom at the origin, computes its one-electron integrals,
   and runs a silent atomic UHF with an HCore guess. An atom whose basis carries
   an ECP (§9) gets that ECP in its core Hamiltonian and runs with
   \(Z - n_\text{core}\) electrons, so its density matches the valence-only
   molecule.
3. **Apply shell-wise spherical averaging** — the raw atomic density is not
   rotationally invariant because Cartesian \(p,d,f,\dots\) components can
   carry directional bias. `spherical_average_atomic_density` replaces each
   shell block by a spherically averaged form while preserving the shell
   population in the atomic AO metric.
4. **Assemble and scale** — the averaged atomic blocks are inserted
   atom-by-atom into a block-diagonal molecular density, which is scaled to
   the target electron count, \(\mathbf P = \frac{n}{\mathrm{Tr}(\mathbf P_\text{raw}\mathbf S)}\mathbf P_\text{raw}\)
   (`scale_raw_sad`). Open-shell SCF uses the same spin-summed density in both
   channels, scaled to \(n_\alpha\) and \(n_\beta\). The guess is deliberately
   **not** idempotent. The first SCF iteration builds \(\mathbf F[\mathbf P]\),
   diagonalizes it and occupies by orbital energy, which turns it into a proper
   density.

#### Why the SAD guess is not made idempotent

Planck used to "clean up" the raw density: keep its top \(n\) natural orbitals
and rebuild \(\mathbf P = \sum_i \mathbf c_i \mathbf c_i^{\mathsf T}\). That step
looks harmless and is ill-posed. A spherically averaged open-shell atom carries
a *degenerate* fractional shell; oxygen's single \(\beta\) 2p electron becomes
three 2p orbitals at occupation \(1/3\) each. Atomic spin counts also need not
add up to the molecule's: triplet water assembled from a triplet O and two
doublet H has 7 \(\alpha\) and 3 \(\beta\) raw electrons, against 6 and 4. So the
fourth \(\beta\) orbital has to be chosen from three exactly degenerate ones,
and the eigensolver, not chemistry, decides which.

The projection also used the wrong metric. A density is *contravariant*, so its
orthonormal form is \(\mathbf S^{1/2}\mathbf P\mathbf S^{1/2}\) (eigenvalues of
\(\mathbf{PS}\), the natural occupations). The code used
\(\mathbf S^{-1/2}\mathbf P\mathbf S^{-1/2}\), the transform for a Fock-like
matrix. Fixing only the metric made things *worse*. The wrong metric had mixed
in the hydrogen overlap and lifted the degeneracy in a molecule-aware
direction. The right one reproduces the atomic degeneracy exactly, and triplet
water then fell into a UHF state 0.103 Eh above the ground state. The same
arbitrary choice also broke the point-group symmetry that the raw density has,
so full-symmetry SCF aborted on NH₃ and benzene.

**The lesson.** When an arbitrary choice sits inside a guess, a bug can hold the
accidental tie-break that makes it work, and fixing the bug exposes the choice.
Remove the choice instead: the raw density is group-invariant and needs no
selection, and the first diagonalization occupies orbitals by energy, which is
what the projection was trying to do.

In `src/scf/scf.cpp`, the SAD path is selected before the usual HCore/SAO
guess construction:

- `run_rhf` calls `compute_sad_guess_rhf`
- `run_uhf` calls `compute_sad_guess_open_shell`
- `run_rohf` also calls `compute_sad_guess_open_shell`

So SAD is available for all three SCF flavors currently implemented by Planck.

### When the Guess Matters

Different initial guesses can converge to **different SCF stationary points**.
This is not a bug. SCF does not minimize the energy directly; it solves the
fixed-point equation \([\mathbf F, \mathbf P] = 0\), and any density whose
Fock eigenvectors reproduce that density is a valid solution. The global
minimum is one such fixed point, but for a symmetric molecule there can be
others — broken-symmetry stationary points where the density localizes
asymmetrically across equivalent atoms. DIIS converges to whichever fixed
point lies in the same basin as the initial guess.

The two subsections below switch from this general SCF lesson to Planck-
specific material: first a concrete validation case, then a historical SAD
pitfall that turned out to be a convergence-test defect.

#### Case Study: Planar Ethylene Without Symmetry

A clean illustration is RHF/3-21G on planar ethylene with `use_symm false`:

| Guess  | Iterations | Total energy (Eh)    | Dipole (D) | Core MOs (Eh)        |
|--------|------------|----------------------|------------|----------------------|
| HCore  | 27         | \(-77.38375\)        | \(-2.78\)  | \(-11.306, -11.043\) |
| SAD    | 89         | \(-77.41957\)        | \( 0.00\)  | \(-11.174, -11.174\) |

The HCore solution is **0.036 Eh (≈22.5 kcal/mol) higher** than the SAD
solution. Two diagnostics tell us what went wrong:

1. **The two carbon \(1s\) core orbitals are split by 0.26 Eh under HCore but degenerate to within \(2\times10^{-6}\) Eh under SAD.**
   Ethylene's two carbons are equivalent, so the core orbitals must form a
   near-degenerate symmetric/antisymmetric pair. The HCore solution has
   localized one core onto each carbon individually rather than forming
   the symmetry-adapted combination.
2. **A 2.78 D dipole along the C–C axis.** Ethylene is centrosymmetric — the
   exact dipole is zero. A non-zero dipole along the bond axis means net
   negative charge has piled up on one carbon (\(\mathrm C^{\delta-}\)) and
   positive charge on the other (\(\mathrm C^{\delta+}\)). The SCF has found
   a charge-transfer broken-symmetry solution.

#### Why does HCore find this and SAD does not?

\(\mathbf H^{core} = \mathbf T + \mathbf V_{ne}\) is totally symmetric — it
commutes with every symmetry operation of the nuclear framework — so its
*eigenvalues* respect the molecular symmetry. But for degenerate eigenvalues,
the *eigenvectors* returned by LAPACK are an arbitrary orthonormal basis of
the degenerate subspace. The two carbon \(1s\) combinations are exactly
degenerate in \(\mathbf H^{core}\) (the carbons are equivalent in the
one-electron Hamiltonian), so LAPACK typically returns the localized
atom-centered pair \(\{1s_L,\,1s_R\}\) rather than the symmetry-adapted pair
\(\{(1s_L+1s_R)/\sqrt2,\,(1s_L-1s_R)/\sqrt2\}\). The initial *density* is the
same either way (it is the sum of the two projectors), but the first Fock
build uses the *occupied orbitals* to construct \(\mathbf K\), and the
exchange contribution is sensitive to whether the occupied space is
represented locally or canonically. From there, DIIS amplifies whatever
small CT-direction component the early iterations contain, and a self-
reinforcing \(\delta\rho \to \delta F \to \delta\rho\) loop along the
charge-transfer mode locks the SCF into the broken-symmetry well.

SAD avoids this two ways. First, the SAD density is *built* from spherically
averaged atomic blocks — equivalent atoms get identical density blocks by
construction, so the initial density already lies in the totally-symmetric
subspace. Second, SAD never goes through a degenerate \(\mathbf H^{core}\)
diagonalization, so there is no LAPACK-basis-choice step that breaks the
two-carbon symmetry arbitrarily.

Two practical fixes for HCore, both confirmed on this case:

- **Turn symmetry on.** With `use_symm true` the Fock matrix is built and
  diagonalized in irrep blocks. The CT rotation that mixes occupied
  \(a_g\) core with virtual \(b_{1u}\) lives across blocks and is therefore
  forbidden. The same HCore input that gave \(-77.3838\) without symmetry
  gives \(-77.41957\) — agreement with SAD to nine decimals — once symmetry
  is enabled.
- **Use SAD.** Cheaper and more general: it works for asymmetric molecules
  too, and it does not require detecting a point group.

The deeper lesson is that broken-symmetry RHF stationary points are real
features of the Hartree-Fock energy surface, not numerical artifacts. They
become genuine ground states for stretched bonds (where RHF fails and UHF
takes over). The instability we hit on equilibrium ethylene is the same
mechanism that drives the well-known RHF \(\to\) UHF transition at bond
dissociation. Treat HCore as a fine guess for asymmetric molecules and
small clusters, but reach for SAD or `use_symm true` whenever the molecule
has equivalent atoms.

#### Historical Pitfall: Isolated-Atom SAD and the Convergence Test

One former Planck bug looked like a guess failure but was really a
convergence-test failure. A lone helium atom in cc-pVDZ, started from SAD,
stopped at \(-2.8551548739\) Eh instead of the correct \(-2.8551604772\) Eh
(the HCore result, which matches PySCF). Both runs reported convergence in five
iterations.

The SAD seed was not in a wrong basin. DIIS extrapolated a Fock matrix whose
diagonalized density exactly reproduced the previous density, so
\(\Delta P \to 0\) and \(\Delta E \to 0\). But the DIIS error
\(\mathbf{FPS}-\mathbf{SPF}\) was still about \(10^{-3}\): the density had
stopped moving without satisfying the SCF stationarity condition. The old
\(\Delta E + \Delta P\) test could not tell the difference.

`is_converged` (`src/scf/scf.cpp`) now also requires the DIIS error to be
below \(\max(\texttt{\_tol\_density}, 10^{-10})\). The floor matters: the DIIS
residual is a product of converged matrices, so it bottoms out in roundoff
(about \(10^{-12}\) on hard open-shell cases) where \(\Delta P\) can reach
exactly zero. One shared threshold would make a very tight `_tol_density`
unreachable. The DIIS error is zero when DIIS is inactive, so non-DIIS paths
are unaffected. The regression case `he_sad_ccpvdz` pins the correct
energy. The general lesson outlives the fix: \(\Delta P\) measures whether the
iteration has *stopped*, while the commutator \([\mathbf F, \mathbf P]\)
measures whether it has *arrived*. A convergence test needs the second.

The same defect turned up later in the Kohn-Sham loops. They computed the
DIIS error but never passed it to `is_converged`; the UKS loop did so only
inside its level-shift branch. A lone helium atom in B3LYP/cc-pVDZ, started
from HCore, stopped after four iterations, \(6.2\times10^{-7}\) Eh too high.
It surfaced as a counterpoise BSSE that disagreed with PySCF (§24).

Passing the error in exposed a second point: the floor depends on the
method. A KS commutator carries XC-grid noise. Planck's pure-SOSCF deadband
also stops on purpose at \(|g| \approx 2\times10^{-9}\), where the KS
residual reads \(4.1\times10^{-10}\). That is above the HF floor, so with HF's
\(10^{-10}\) that run never converged. `is_converged` therefore takes the
floor as a parameter. HF keeps \(10^{-10}\); the KS loops pass \(10^{-8}\),
still five orders of magnitude below a real stall.

### Wavefunction Stability Analysis

The case study above raises a concrete question: how can the SCF tell
whether the converged solution is a global minimum, a broken-symmetry local
minimum, or an unstable stationary point? The answer is **stability
analysis** — diagonalizing the orbital Hessian (the second variation of the
HF energy with respect to occupied-virtual orbital rotations) and checking
its lowest eigenvalues. Negative eigenvalues mean an orbital rotation
exists that lowers the energy.

#### Planck Interface

Planck implements this in [src/scf/stability.cpp](../src/scf/stability.cpp),
gated by the input keywords

```
%begin_scf
    stability_check   .true.   # build orbital Hessian, report lowest eigs
    stability_follow  .true.   # if unstable, rotate along the unstable mode
                               # and re-run SCF
%end_scf
```

#### The Orbital Hessian

Around a converged closed-shell RHF solution, parametrize a small rotation
of the occupied orbitals into virtuals as \(\kappa = \kappa_{ai} (E_{ai} -
E_{ia})\) where \(E_{pq}\) is the singlet excitation operator. Expanding
the energy to second order in \(\kappa\):

\[
E(\kappa) - E(0)
  = \kappa^T \mathbf g
  + \tfrac12 \kappa^T \mathbf H \kappa + \mathcal O(\kappa^3).
\]

At a stationary point \(\mathbf g = 0\), and the question of stability
reduces to the lowest eigenvalue of the **orbital Hessian** \(\mathbf H\).
The key fact is that \(\mathbf H\) splits into independent **singlet** and
**triplet** blocks (because the closed-shell reference is a singlet, the
linear response separates by spin):

| Block | Diagonal \(\mathbf A\) | Coupling \(\mathbf B\) |
|-------|------------------------|------------------------|
| Singlet | \( (\varepsilon_a - \varepsilon_i)\delta + 2(ai|bj) - (ab|ij) \) | \( 2(ai|bj) - (aj|bi) \) |
| Triplet | \( (\varepsilon_a - \varepsilon_i)\delta - (ab|ij) \) | \( -(aj|bi) \) |

The full block-structured Hessian is
\(\begin{pmatrix} \mathbf A & \mathbf B \\ \mathbf B & \mathbf A \end{pmatrix}\)
in the \((X, Y)\) excitation/de-excitation basis. Its eigenvalues come in
\(\pm\)-pairs whose signs are determined by the lowest eigenvalues of
\(\mathbf A \pm \mathbf B\). So three matrix builds answer three physically
distinct questions.

#### The Three Standard RHF Stability Checks

| Check | Matrix | Negative ⇒ |
|-------|--------|------------|
| **Internal real** | \(\mathbf A^S + \mathbf B^S\) | Another *real RHF* solution exists at lower energy |
| **Internal complex** | \(\mathbf A^S - \mathbf B^S\) | A *complex-orbital RHF* would be lower |
| **External triplet** | \(\mathbf A^T + \mathbf B^T\) | A *UHF* solution would be lower (RHF→UHF) |

Explicitly, the three distinct closed-shell response matrices are:

\[
\begin{aligned}
\bigl[\mathbf A^S + \mathbf B^S\bigr]_{ai,bj}
   &= (\varepsilon_a - \varepsilon_i)\delta_{ab}\delta_{ij}
     + 4(ai|bj) - (ab|ij) - (aj|bi), \\
\bigl[\mathbf A^S - \mathbf B^S\bigr]_{ai,bj}
   &= (\varepsilon_a - \varepsilon_i)\delta_{ab}\delta_{ij}
     - (ab|ij) + (aj|bi), \\
\bigl[\mathbf A^T + \mathbf B^T\bigr]_{ai,bj}
   &= (\varepsilon_a - \varepsilon_i)\delta_{ab}\delta_{ij}
     - (ab|ij) - (aj|bi).
\end{aligned}
\]

Notice the sign on \((aj|bi)\): \(\mathbf A^S - \mathbf B^S\) and
\(\mathbf A^T + \mathbf B^T\) are genuinely different matrices (an earlier bug
in Planck used \(\mathbf A^T - \mathbf B^T\), which algebraically duplicated
\(\mathbf A^S - \mathbf B^S\) and missed the stretched-H\(_2\) RHF→UHF
instability; `src/scf/stability.cpp` now implements `RHFChannel::TripletAplusB`).

#### UHF Stability

For UHF the orbital Hessian has \(\alpha\alpha\), \(\alpha\beta\),
\(\beta\alpha\), and \(\beta\beta\) blocks. Two physically distinct checks
are reported:

- **Internal UHF→UHF** (spin-conserving) — the real-rotation Hessian
  \(\mathbf A + \mathbf B\) on \(\alpha\alpha \oplus \beta\beta\), with the
  \(\alpha\beta\) Coulomb cross-coupling included. Negative ⇒ another UHF
  stationary point is lower.
- **External UHF→GHF** (spin-flip) — couples \(\alpha\)-occupied to
  \(\beta\)-virtual rotations. Planck reports a diagonal-only approximation
  here (just \(\varepsilon^\beta_a - \varepsilon^\alpha_i\) gaps) since
  full GHF stability requires extra cross-spin two-electron blocks and
  Planck does not yet support a GHF reference to follow into.

In spin orbitals, \(A_{ia,jb} = (\varepsilon_a - \varepsilon_i)\delta +
\langle aj\Vert ib\rangle\) and \(B_{ia,jb} = \langle ab\Vert ij\rangle\).
Integrating out spin gives the internal matrix block by block:

| Block | \(\mathbf A + \mathbf B\) |
|-------|---------------------------|
| same spin (\(\alpha\alpha\), \(\beta\beta\)) | \((\varepsilon_a - \varepsilon_i)\delta + 2(ai|bj) - (ab|ij) - (aj|bi)\) |
| opposite spin (\(\alpha\beta\)) | \(2(ai|bj)\) |

The opposite-spin block has no exchange, so there \(\mathbf A = \mathbf B =
(ai|bj)\) and \(\mathbf A - \mathbf B = 0\).

**A pitfall worth knowing.** Planck's UHF check once used \(\mathbf A -
\mathbf B\) in the same-spin blocks (the closed-shell complex/triplet form
\(-(ab|ij) + (aj|bi)\)) and \(\mathbf A + \mathbf B\) in the cross-spin
block. Each block looked plausible on its own, but together they make a
matrix that is neither test. It still reported negative eigenvalues, but its
lowest mode was not a direction in which the energy falls, so following it
rotated the orbitals and the SCF slid straight back to the same saddle. The
rule that would have caught it: **every block of one stability matrix must
come from the same combination, \(\mathbf A + \mathbf B\) for real
rotations or \(\mathbf A - \mathbf B\) for complex ones.**

#### ROHF Stability

An ROHF determinant has one set of spatial orbitals for both spins, split
into closed (doubly occupied), open (singly occupied, \(\alpha\)) and virtual
orbitals. A rotation must move both spins together, so there is one
generator \(\kappa\) for both, and its nonredundant part has three blocks:

| Block | Rotates | Which spins see an occupied→empty change |
|---|---|---|
| virtual ← closed | \(\kappa_{ai}\) | \(\alpha\) and \(\beta\) |
| virtual ← open | \(\kappa_{at}\) | \(\alpha\) only |
| open ← closed | \(\kappa_{ti}\) | \(\beta\) only |

Rotations within the closed, open or virtual space leave the energy
unchanged and are dropped. The Hessian of \(E(C e^{\kappa})\) over these
three blocks is `OrbitalHessian::rohf`
([src/post_hf/orbital_hessian.cpp](../src/post_hf/orbital_hessian.cpp)),
the same operator the ROMP2 gradient's Z-vector solves with. Applied to a
trial rotation it needs, per spin \(\sigma\) with occupation \(n_\sigma\) and
the full MO spin Fock \(F_\sigma = C^{\mathsf T} F^{AO}_\sigma C\) (all blocks,
because ROHF orbitals do not diagonalize either spin Fock):

\[
d_\sigma = [\kappa, n_\sigma], \qquad
G_\sigma = C^{\mathsf T}\bigl(J(D_\alpha + D_\beta) - K(D_\sigma)\bigr) C,
\quad D_\sigma = C d_\sigma C^{\mathsf T},
\]
\[
Y = \sum_\sigma \tfrac12\bigl([d_\sigma, F_\sigma] + [n_\sigma, [F_\sigma, \kappa]]\bigr)
    + [n_\sigma, G_\sigma], \qquad (\mathbf A x)_{pq} = \tfrac12 (Y_{qp} - Y_{pq}).
\]

One J/K build per trial vector, as for RHF and UHF. Stability analysis
materializes \(\mathbf A\) column by column and diagonalizes it
(`analyze_rohf_stability` in
[src/scf/stability.cpp](../src/scf/stability.cpp)).

**The scale.** \(\mathbf A\) is \(\tfrac12 \partial^2 E/\partial x\,\partial x\)
for one rotation shared by two spins. On a closed shell that is twice the RHF
singlet \(\mathbf A + \mathbf B\): the shared rotation is the UHF operator on
\([x, x]\) summed over spins. Planck reports half its eigenvalue, so a
closed-shell ROHF gives exactly the RHF real-internal value (water⁺'s
geometry, neutral, 6-31G: both \(+0.3573571\)). Against PySCF that is
`rohf_internal` / 4, the same factor as RHF.

**No ROHF → UHF channel.** The RHF → UHF triplet test asks whether relaxing
a constraint lowers the energy at a point that is stationary for the
relaxed problem too. An ROHF determinant is not a stationary point of UHF
(its spin Focks have nonzero occupied–virtual blocks), so the UHF energy
falls from ROHF at first order, not second, and a Hessian test says nothing.
PySCF's `rohf_external` is not implemented for the same reason. To compare,
run UHF.

#### Following an Unstable Mode

When a check fires, one can rotate the orbitals along the lowest unstable
eigenvector and re-run SCF. Planck exposes this through
`stability_follow .true.` and implements the
rotation with the eigenvector \(R_{ai}\) (reshaped \(n_v \times
n_o\)) by the standard SVD trick: writing \(R = U_R \Sigma V_R^T\),

\[
\exp\!\begin{pmatrix} 0 & -R^T \\ R & 0 \end{pmatrix}
  = \begin{pmatrix} V_R \cos\Sigma\, V_R^T & -V_R \sin\Sigma\, U_R^T \\
                    U_R \sin\Sigma\, V_R^T &  U_R \cos\Sigma\, U_R^T
    \end{pmatrix}.
\]

This is exactly unitary at any step size, so the orbitals stay orthonormal.

Two follow modes are implemented in Planck:

- **RHF → UHF (triplet external)** — the most common case. Planck promotes
  the calculator to UHF using a two-step broken-symmetry guess:

  1. **HOMO–LUMO mix on beta only.** Rotate \(\beta_{\text{HOMO}}\) and
     \(\beta_{\text{LUMO}}\) by \(\pi/8\) (22.5°). This makes the alpha and
     beta occupied spaces explicitly different along the frontier, *regardless
     of what the unstable eigenvector mostly points at*. Without this step,
     unstable modes that pick up mostly core-orbital character leave the
     frontier closed-shell, and UHF re-symmetrizes back to the starting RHF.
  2. **Apply the eigenvector rotation as a sharpening step.** Alpha gets
     \(+\,s\,R\), beta gets \(-\,s\,R\). This guides the SCF toward the
     specific lower stationary point identified by the analyzer.

  The step \(s\) is adaptive: \(|\lambda| < 10^{-2}\) uses the user-supplied
  default of `0.05 rad`; \(|\lambda| \ge 10^{-2}\) bumps to \(\pi/4 = 0.785 rad\),
  the standard "break-symmetry-hard" amplitude.

- **Internal RHF→RHF, UHF→UHF, or ROHF→ROHF** — Planck tries **both**
  directions (\(+s\,R\) and \(-s\,R\), `follow_both_directions` in
  `src/scf/stability.cpp` and the matching path in `src/dft/driver.cpp`) and
  keeps whichever converged solution has the lower energy. The seeded density
  is read by SCF via the `ReadDensity` guess path, so no fresh HCore/SAD step
  happens. The step follows the same adaptive rule (`follow_step` in
  `stability.cpp`): 0.05 rad, or \(\pi/4\) when \(\lambda < -10^{-2}\). A
  fixed 0.05 rad along a normalized mode spread over thousands of \((a,i)\)
  pairs barely moves any single orbital, and a deep saddle simply pulls the
  SCF back. ROHF rotates its common orbitals by the full three-block generator
  (`apply_orbital_rotation`) and rebuilds both spin densities from them.

#### What Following Actually Finds

Following an instability is genuinely re-running SCF from a different
starting point — it inherits all the convergence behavior of the underlying
solver. In particular, if the rotated reference is close to *another*
instability (e.g. ethylene RHF at small basis is itself unstable to UHF in
addition to the broken-symmetry RHF), the follow may land on yet another
stationary point lower than the original. This is correct behavior and
matches every published stability code: the follow finds *some* lower
stationary point, not necessarily the *physical* ground state. For
ethylene/3-21G specifically, the post-follow UHF lands at \(E = -77.5245\)
with \(\langle S^2\rangle \approx 1.04\), which is a deeply spin-broken
biradical solution — real, but unphysical for closed-shell ethylene at
equilibrium. Larger basis sets and more correlation eliminate this
spurious low UHF.

**One follow can land on another saddle, so Planck checks again.** After
each follow the HF driver (`check_stability` in
[src/hf_driver.cpp](../src/hf_driver.cpp)) re-runs the analysis and follows
again while a channel is unstable, up to four times, then warns. ROHF NO2 in
STO-3G from the H_core guess shows why one follow is not enough
(`tests/inputs/regression/rohf_correlation/no2_rohf_stability_follow_sto3g.hfinp`):

| Step | Energy (Eh) | λ_min |
|---|---|---|
| H_core ROHF | −201.1151376894 | −0.0618987 (unstable) |
| after follow 1 | −201.2388037869 | −0.0575892 (unstable) |
| after follow 2 | −201.2681143176 | +0.0200605 (stable) |

PySCF's `rohf_internal` follow takes the same two steps to the same three
energies and eigenvalues, every printed digit. Before the repeat was added
Planck stopped after the first follow, on the second saddle, and reported
nothing more. `planck-dft` still follows once.

#### Worked Example: When ROHF Comes Out Below UHF

A variational argument says UHF can never lie above ROHF for the same
state: an ROHF determinant is a UHF determinant with the extra constraint
that the \(\alpha\) and \(\beta\) spatial orbitals coincide. So if a run
reports \(E_\text{ROHF} < E_\text{UHF}\), the UHF did not converge to a
minimum. Here is a real case: the doublet cation of a four-water chain in
cc-pVDZ (Cartesian), started from the core-Hamiltonian guess.

| Solution | Energy (Eh) | Status |
|---|---|---|
| UHF from `guess hcore` (Planck) | −303.6695294 | saddle, above ROHF |
| UHF from `guess sad` (Planck) | −303.6687483 | saddle, above ROHF |
| UHF from hcore (PySCF) | −303.6674821 | saddle, above ROHF |
| ROHF (Planck and PySCF) | −303.6870543 | agree to 1e-8 |
| UHF hcore + `stability_follow` (Planck) | **−303.7136062** | stable |
| UHF hcore + follow (PySCF) | **−303.7136062** | stable, within 1.7e-9 |
| UHF minao + follow (PySCF) | −303.7247803 | stable, lower still |

Three lessons:

1. **Converging is not the same as reaching a minimum.** DIIS drives the
   orbital gradient to zero, and a saddle has zero gradient too. Here two
   different guesses converge to two different saddles, in both codes.
2. **Stability analysis plus following is the remedy**, and it is only as
   good as the Hessian it builds (the pitfall above) and the step it takes.
   With both right, the follow lands where PySCF's does.
3. **There is more than one stable minimum.** PySCF's minao path finds a
   lower one. Stability analysis guarantees a local minimum, not the global
   one, so for open-shell systems compare a few guesses when the answer
   matters.

#### Planck Validation Note: Twisted Ethylene, Guess Sensitivity, and the STO-3G Pathology

A clean illustration of how guess choice, basis flexibility, and the follow
machinery interact comes from running 90°-twisted ethylene
(`tests/inputs/regression/hf/ethylene_rhf_stability_unstable.hfinp`) across four
basis sets with two guesses each (HCore vs SAD), once with
`stability_follow .false.` and once with `.true.` and `max_cycles 300`.

**Pre-follow RHF (just `stability_check`)**:

| Basis    | Guess | Iters | E(RHF) / Eh    | RHF→RHF (real,int) | Notes |
|----------|-------|------:|---------------:|--------------------|-------|
| STO-3G   | HCore | 75    | −76.85549982   | +0.108 stable     | Stable RHF basin |
| STO-3G   | SAD   | 74    | −76.85549982   | +0.108 stable     | Same basin |
| 3-21G    | HCore | 39    | −77.38375253   | **−0.071 UNSTABLE** | Wrong basin |
| 3-21G    | SAD   | 56    | **−77.41957055** | +0.068 stable   | Correct basin (lower by 36 mEh) |
| 6-31G    | HCore | 93    | −77.79102440   | −0.069 UNSTABLE   | Same basin both guesses |
| 6-31G    | SAD   | 54    | −77.79102440   | −0.069 UNSTABLE   | Same basin both guesses |
| cc-pVDZ  | HCore | 46    | −77.83343086   | −0.061 UNSTABLE   | Same basin both guesses |
| cc-pVDZ  | SAD   | 28    | −77.83343086   | −0.061 UNSTABLE   | Same basin both guesses |

Three observations are useful for teaching:

1. **STO-3G is too small to expose the real-internal RHF instability.** The
   minimal basis only sees the external triplet instability, λ ≈ −2.6 × 10⁻³.
   No second RHF basin is visible because the basis cannot represent the
   broken-symmetry RHF.
2. **3-21G is the only basis where guess choice splits which RHF basin is reached.**
   Pre-follow, HCore lands on a real-internally unstable RHF stationary point
   (a saddle on the RHF manifold) and SAD lands on the true RHF minimum 36
   mEh lower. 6-31G and cc-pVDZ both have enough flexibility that DIIS funnels
   both guesses into the same RHF basin (they converge to identical Fock
   matrices to all printed digits).

   **What actually decides the 3-21G basin (found 2026-11-07): roundoff, not
   only the guess.** At the exact 90° twist the molecule is D2d. The two carbon
   p orbitals then form a degenerate e pair, and at the second SCF iteration
   that pair is exactly the HOMO/LUMO pair (gap ~1e-15). Closed-shell RHF must
   doubly occupy one direction in that pair. The eigensolver's choice of
   direction is set by last-bit noise, and two different solutions lie
   downhill from it:
   - a **zwitterion**, with both electrons on one carbon: −77.38375253,
     dipole 2.78 D, unstable in every channel;
   - a **covalent** state, with the pair shared by both carbons:
     −77.41957055, no dipole, real-internally stable.

   PySCF behaves the same way. Its `1e` and `atom` guesses give the zwitterion
   (on opposite carbons) and `minao`/`huckel` the covalent state. Adding
   1e-15 of random noise to H_core flips its `1e` result to the covalent state
   in 9 of 10 seeds. Planck's HCore run reached the zwitterion only by roundoff
   luck. A change to the nuclear-attraction kernel that reordered a sum moved
   it to the covalent state.

   The regression input is therefore no longer exactly D2d. It pyramidalizes
   the second CH₂ by 0.20 Å and uses `guess sad`. That opens the gap to
   8.4e-4, and every PySCF guess and noisy seed reaches one zwitterion,
   −77.3844126695 (dipole −2.83 D). Planck matches it to every printed digit.
   The tables here were measured on the exact D2d geometry.

   **The lesson:** when a test pins a symmetry-broken solution, check whether
   a degenerate HOMO/LUMO pair exists at some SCF iteration. If it does,
   break the symmetry in the input, not by luck.
3. **For 6-31G and cc-pVDZ the converged RHF is itself real-internally unstable.**
   The guess didn't matter because there's only one RHF basin reachable from
   either guess — but that basin is not even an RHF minimum.

**After follow with `stability_follow .true., max_cycles 300, use_diis .true.`**:

| Basis    | Guess | UHF iters | E(UHF) / Eh    | Converged? |
|----------|-------|----------:|---------------:|-----------|
| STO-3G   | HCore | 300+      | −76.79737861   | **❌ DIIS stalls** |
| STO-3G   | SAD   | 96        | −77.00413153   | ✅         |
| 3-21G    | HCore | 220       | −77.52454006   | ✅         |
| 3-21G    | SAD   | 172       | −77.52454006   | ✅         |
| 6-31G    | HCore | 126       | −77.93022197   | ✅         |
| 6-31G    | SAD   | 145       | −77.93022197   | ✅         |
| cc-pVDZ  | HCore | 194       | −77.96312737   | ✅         |
| cc-pVDZ  | SAD   | 101       | −77.96312737   | ✅         |

Three of the four basis sets converge HCore = SAD to all 10 printed digits
after follow — the broken-symmetry UHF is the unique reference, and the
follow machinery dissolves the guess dependence. The 3-21G HCore/SAD pre-
follow gap of 36 mEh shrinks to < 1 nEh (10⁻¹⁰ Eh) post-follow.

**The STO-3G HCore pathology — and what actually causes it.** STO-3G HCore
is the one combination where the follow does not converge with default
DIIS settings. The failure mode is *not* energy-lowering failure: the
energy is dead flat at −76.79737861 from iteration ~100 onward, with
ΔE = 0 to 10 digits, while the density oscillates persistently with
`Max(D)` in the 10⁻⁹ – 10⁻⁶ range — never satisfying the density threshold
`_tol_density = 1e-10`. From the iteration trail past iteration 100:

```
212  -76.7973786094   ΔE=0e+00   RMS(D)=2.97e-08   Max(D)=1.37e-07   DIIS=9.55e-08
…
300  -76.7973786095   ΔE=0e+00   RMS(D)=2.85e-09   Max(D)=2.33e-08   DIIS=1.53e-09
```

The decisive diagnostic is what happens when DIIS is turned off
(`use_diis .false.`) with everything else identical:

| Run | use_diis | UHF iters | E(UHF) / Eh    | Converged? |
|---|---|---:|---:|---|
| STO-3G HCore (DIIS on)  | .true.  | 300+ | −76.79737861   | ❌ |
| STO-3G HCore (DIIS off) | .false. | **45** | **−77.00413153** | **✅** |
| STO-3G SAD  (DIIS on)   | .true.  | 96   | −77.00413153   | ✅ |

Without DIIS, HCore converges in **45 iterations** — fewer than SAD with
DIIS — to **exactly the same UHF energy** as SAD (−77.0041315259 Eh). This
is the cleanest possible attribution: the proximate cause of the failure
is **DIIS itself**, not the guess, not the basis size, not the follow
step. Plain Roothaan-Hall iteration from the same HCore-derived,
follow-rotated starting orbitals reaches the correct broken-symmetry UHF
without difficulty.

What is going on physically:

1. The post-follow starting orbitals from HCore sit near a region of the
   UHF energy surface where two broken-symmetry density solutions are
   almost degenerate (their energy difference is below 10⁻¹⁰ Eh). The
   plain SCF map between these two densities is *contractive* — fixed-point
   iteration converges to one of them in tens of cycles.
2. DIIS extrapolates the next Fock matrix from a linear combination of
   recent iterates that minimizes the predicted error
   `e = FPS − SPF`. When two physically distinct densities both produce
   small `e` and the energy gradient is essentially zero in the subspace
   that distinguishes them, DIIS has no useful signal to choose between
   them. The extrapolated Fock alternates between Fock matrices that
   would each individually contract toward a different solution. The
   density iterates limit-cycle.
3. The contraction toward either single solution that plain Roothaan-Hall
   would provide is destroyed by the DIIS averaging: each cycle the
   averaging pulls the density back across the watershed.

Why this hits *only* STO-3G HCore and not the other seven combinations:

- **STO-3G** is the only basis where the post-follow starting density
  sits this close to the watershed. With one 2p shell per carbon and no
  polarization, the broken-symmetry singlet has very limited variational
  freedom — multiple near-degenerate UHF densities exist within nano-
  hartree of each other. Larger bases break this near-degeneracy and the
  DIIS error vector picks a unique direction.
- **HCore** is the only guess in STO-3G that lands in a real-internally
  *stable* RHF basin (λ_min(real,int) = +0.108, the largest of any basis
  / guess combination). The follow's small eigenvector rotation
  (eig_step = 0.05 rad, since |λ_triplet| = 2.6 × 10⁻³ < 10⁻²) plus the
  π/8 β HOMO–LUMO mix gives a starting point that is exactly *between*
  the two broken-symmetry wells rather than inside one of them. SAD
  starts from projected atomic densities that already break the alpha/
  beta symmetry on the C 2p shell, placing the post-follow starting
  point inside one well from the start.

So the four ingredients are: (a) STO-3G's tiny variational space hosts a
near-degenerate pair of UHF stationary points, (b) HCore + small
follow step lands the starting density on the watershed, (c) plain SCF
iteration from there *would* contract into one of them, but (d) DIIS
averages across the watershed and locks the iteration into a limit cycle.
Removing any one of (a), (b), or (d) restores convergence — the other
runs in the table prove this experimentally:

- Remove (a): bigger basis (3-21G, 6-31G, cc-pVDZ HCore) → converges with
  DIIS.
- Remove (b): better guess (STO-3G SAD) → converges with DIIS.
- Remove (d): STO-3G HCore with `use_diis .false.` → converges in 45
  cycles.

**Pedagogical takeaways.** Three lessons generalize beyond this specific
case:

- DIIS is not a free win. It dramatically accelerates convergence when
  the SCF map is approximately linear and there is a single attractor,
  but it can *prevent* convergence when the iteration sits near the
  watershed of two near-degenerate solutions and the gradient signal in
  that subspace is below the DIIS error scale. The classic remedies are
  (i) initial damping or level-shifting until the density is clearly in
  one basin, (ii) DIIS reset when the error vector ceases to shrink, or
  (iii) plain Roothaan-Hall fallback in the late iterations.
- Reading the iteration trail matters. ΔE = 0 to all digits with
  `Max(D)` 10⁻⁷–10⁻⁸ *never* satisfying the density threshold is the
  signature of DIIS limit-cycling between near-degenerate stationary
  points, not of slow convergence — bumping `max_cycles` will not help.
  The right diagnostic experiment is a one-line change to `use_diis
  .false.` and rerun.
- Guess-dependent pre-follow results like the 3-21G 36 mEh splitting are
  not numerical noise. They are real evidence of multiple SCF stationary
  points and should always be cross-checked by enabling stability
  analysis. After following, hcore = sad to 10 digits is the signal the
  underlying reference is unique.

#### Cost

The orbital Hessian is dense in the occupied-virtual space:
\((n_v \cdot n_o)^2\) doubles per channel. For ethylene/3-21G that is
\((18 \cdot 8)^2 \approx 165\) KB per matrix; for a 100-basis closed-shell
system it is \(\approx 35\) MB. The cost of the AO\(\to\)MO transform is
already amortized with the CPHF code path. For systems above a few hundred
basis functions, replace the dense diagonalization with a Davidson
iteration on the matrix-vector product — Planck does not yet do this.

### SCF Iteration Loop

Each RHF iteration in `run_rhf`:

1. Compute \(G_{\mu\nu}[P]\) from the current density: from the stored ERI
   tensor via `_compute_fock_rhf`, or on the fly. Direct SCF builds it
   incrementally, \(\mathbf G = \mathbf G_\text{prev} + \mathbf G[\mathbf P -
   \mathbf P_\text{prev}]\) (`direct_fock_rhf` / `direct_fock_uhf` in
   `scf.cpp`; see "Density-Weighted Screening and the Incremental Fock
   Build" in §9)
2. Form \(\mathbf F = \mathbf H^{core} + \mathbf G\)
3. Compute the current energy
4. Form the DIIS error vector and call `diis.push(F, e)`; if DIIS is ready,
   replace \(\mathbf F\) with the extrapolated Fock
5. Transform to orthonormal basis: \(\mathbf F' = \mathbf X^T \mathbf F \mathbf X\)
6. Diagonalize \(\mathbf F' \mathbf C' = \mathbf C' \boldsymbol\varepsilon\)
7. Back-transform: \(\mathbf C = \mathbf X \mathbf C'\)
8. Build new density \(P_{\mu\nu} = 2\sum_i^{occ} C_{\mu i} C_{\nu i}\)
9. Test convergence (`is_converged` in `src/scf/scf.cpp`, for `iteration > 1`):
   \(|\Delta E| < \epsilon_E\), \(\|\Delta P\|_{\text{RMS}} < \epsilon_P\),
   \(\|\Delta P\|_{\max} < \epsilon_P\), and (when DIIS is active)
   \(\|\mathbf e\|_{\text{RMS}} < \max(\epsilon_P, \text{diis\_stall\_floor})\)
10. On convergence, if step 4 extrapolated, diagonalize the true \(\mathbf F\)
    once more and store those orbitals, energies and density
    (`diagonalize_fock`; see "The Converged Orbitals Must Come From the True
    Fock" in §7)

Convergence is declared when all active criteria are simultaneously satisfied.

### Level Shifting

In UHF (`run_uhf` in `src/scf/scf.cpp`) and UKS (`src/dft/ks_scf.cpp`), if
`_level_shift > 0`, the virtual subspace is shifted upward by \(\Delta\) before
each diagonalization by adding the AO-metric virtual-space projector directly
to the AO Fock matrix (`make_level_shift_matrix` in `src/scf/scf.cpp`,
`build_uks_level_shift_matrix` in `src/dft/uks_level_shift.cpp`):

\[
\mathbf F^{\text{shifted}} = \mathbf F + \Delta\bigl(\mathbf S - \mathbf S \mathbf P \mathbf S\bigr)
\]

(RHF, ROHF, and RKS do not apply `_level_shift`.) This increases the
HOMO–LUMO gap and prevents UHF/UKS from alternating between states with
different orbital occupations, at the cost of slower convergence near the
solution. At convergence, the unshifted Fock matrix is diagonalized once more
so the stored orbital energies are not shifted.

---

## 7. DIIS Convergence Acceleration

Pulay's Direct Inversion in the Iterative Subspace (DIIS) accelerates SCF
convergence by extrapolating a Fock matrix from a stored subspace of recent
Fock matrices that minimizes the residual.

### Error Metric

The Pulay error vector at iteration \(k\) is the FPS-SPF commutator in the
orthonormal basis:

\[
\mathbf e_k = \mathbf X^T(\mathbf F_k \mathbf P_k \mathbf S - \mathbf S \mathbf P_k \mathbf F_k)\mathbf X
\]

When the SCF is converged, \(\mathbf F\) and \(\mathbf P\) commute and
\(\mathbf e = \mathbf 0\). The norm \(\|\mathbf e\|_{RMS}\) is the primary
convergence diagnostic.

### DIIS Linear System

Given \(m\) stored pairs \(\{(\mathbf F_k, \mathbf e_k)\}\), find coefficients
\(\{c_k\}\) such that:

\[
\mathbf F^{extrap} = \sum_{k=1}^m c_k \mathbf F_k
\quad \text{subject to} \quad \sum_k c_k = 1
\]

minimizes \(\|\sum_k c_k \mathbf e_k\|^2\). Using a Lagrange multiplier
\(\lambda\) for the constraint, this becomes the augmented linear system:

\[
\begin{pmatrix} \mathbf B & -\mathbf 1 \\ -\mathbf 1^T & 0 \end{pmatrix}
\begin{pmatrix} \mathbf c \\ \lambda \end{pmatrix}
=
\begin{pmatrix} \mathbf 0 \\ -1 \end{pmatrix}
\]

where \(B_{ij} = \mathrm{Tr}(\mathbf e_i^T \mathbf e_j)\).

In practice this constrained linear system is solved with a numerically stable
factorization of the augmented matrix. The DIIS subspace is typically capped at
a small fixed dimension, with the oldest vectors discarded when the subspace
fills.

### The Converged Orbitals Must Come From the True Fock

Each iteration diagonalizes \(\mathbf F^{extrap}\), not the Fock matrix built
from the current density. Near convergence the two agree to within the DIIS
residual, so it is tempting to keep the eigenpairs of \(\mathbf F^{extrap}\)
as "the" converged orbitals and orbital energies. That is wrong, and Planck
did it until 2026-10-27.

The extrapolation is chosen to make the *commutator* small, and the
commutator does not see eigenvalues. Take H2 in STO-3G: there are two
spatial functions, and symmetry fixes the occupied orbital, so every symmetric
density commutes with every Fock matrix and every error vector is \(\sim
10^{-16}\). The DIIS weights are then decided by rounding noise, and
\(\mathbf F^{extrap}\) can carry an earlier iteration's Fock matrix (in a
geometry optimization, one built from the previous geometry's density). It has
the right eigenvectors and the wrong eigenvalues.

Nothing in the SCF output notices: the energy depends on the density, which
is right. The analytic gradient notices, because its Pulay term uses
\(W = \sum_i \varepsilon_i C_i C_i^{\mathsf T}\) (§14). In the H2 geometry
optimization the step-1 Pulay term was off by \(1.6\times10^{-3}\) Ha/Bohr,
and the line search failed. The bug was hidden whenever the DIIS error came
out exactly zero, which turns on the last bits of the geometry, so it appeared
or vanished with unrelated summation-order changes.

The fix is the one PySCF uses: when an iteration converges after a DIIS
extrapolation, diagonalize the true Fock once more and store those orbitals,
energies and density (`diagonalize_fock` in `run_rhf`; the same step in
`run_uhf` and in the RKS/UKS loops). UHF already did this for a level shift,
for the same reason: a shifted Fock has the right eigenvectors and shifted
eigenvalues. ROHF is unaffected, since its stored energies are
\(\mathrm{diag}(C^{\mathsf T} F^\alpha C)\) of the true Fock and its \(W\) is
built from Fock matrices (§14).

The general lesson: a quantity whose convergence test cannot see it is not
converged just because the test passed.

### SOSCF: Second-Order SCF

DIIS accelerates convergence by extrapolating the Fock matrix, but it is
fundamentally a first-order method: each step still diagonalizes a Fock
matrix, and near a stationary point the residual can decay only linearly.
**SOSCF** (second-order SCF) instead takes a genuine Newton step in orbital
rotation space, giving quadratic convergence near the minimum — the same
kind of acceleration CASSCF's orbital optimization already uses (§19), reused
here for the much simpler unconstrained RHF case.

#### The RHF Orbital Gradient and Hessian

Parameterize a trial rotation of the current occupied/virtual orbitals by an
antisymmetric matrix \(\boldsymbol\kappa\) restricted to the occupied-virtual
block (\(\kappa_{ai}\), rotations within the occupied or within the virtual
block are a redundant gauge freedom that changes neither the density nor the
energy). To second order in \(\boldsymbol\kappa\),
\[
E(\boldsymbol\kappa) = E_0 + \mathbf g^T \boldsymbol\kappa_{\text{vec}}
    + \tfrac12 \boldsymbol\kappa_{\text{vec}}^T \mathbf A\, \boldsymbol\kappa_{\text{vec}}
    + O(\kappa^3),
\]
where \(\boldsymbol\kappa_{\text{vec}}\) packs the independent \(\kappa_{ai}\)
entries. The gradient is the occupied-virtual block of the Fock matrix in the
MO basis,
\[
g_{ai} = F^{\text{MO}}_{ai},
\]
which vanishes at the SCF stationary point exactly when \(\mathbf F^{\text{MO}}\)
is diagonal — the same condition DIIS's commutator error targets, seen from
the orbital-rotation side instead of the AO-matrix side. The Hessian is the
RHF orbital Hessian already used elsewhere in Planck for the MP2 Z-vector /
CPHF equations (`OrbitalHessian`, §15):
\[
A_{ai,bj} = (\varepsilon_a - \varepsilon_i)\,\delta_{ab}\delta_{ij}
    + 4(ai|jb) - (ab|ji) - (aj|bi).
\]
A Newton step solves \(\mathbf A\, \boldsymbol\kappa_{\text{vec}} = -\mathbf g\)
and is applied with the same Cayley-transform-plus-Löwdin-cleanup map CASSCF
uses to turn \(\boldsymbol\kappa\) into a new, still-orthonormal \(\mathbf C\)
(§19). Reusing this existing machinery — the generic augmented-Hessian (CIAH)
solver and the RHF orbital Hessian — meant SOSCF needed no new numerical
solver of its own, only the callbacks that supply it with \(\mathbf g\) and
\(\mathbf A\cdot\mathbf x\).

**A subtlety that only shows up by direct measurement:** the gradient and
Hessian must be evaluated in the basis that diagonalized the *previous*
iteration's Fock, contracted against the *current* iteration's Fock — not
recomputed after a fresh diagonalization of the current Fock. Diagonalizing
first and then reading the occupied-virtual block off the result gives
\(\mathbf g \approx \mathbf 0\) by construction (that is what diagonalizing
means), regardless of how far the SCF actually is from convergence. This was
found only by comparing the analytic \(\mathbf g\) and \(\mathbf A\) against
a numerical finite difference of the true \(E(\boldsymbol\kappa)\) — the same
oracle check any second-derivative implementation should be validated
against before trusting it in a solver.

#### Transient Window, Not a Permanent Replacement

Like PySCF and ORCA's own SOSCF implementations, Planck runs the augmented-
Hessian step as a **transient accelerator**: SCF starts with DIIS, switches
to a small, fixed number of SOSCF iterations (`scf_soscf_cycles`, default 3)
once triggered, then hands control back to DIIS to finish. The trigger can be
a fixed iteration (`scf_soscf_start`), the DIIS error norm \(\|\mathbf e\|\)
dropping below a threshold (`scf_soscf_diis_tol`) after a minimum number of
iterations (`scf_soscf_min_iter`), or—in UKS—automatic stall detection
(`scf_soscf_auto_stall`, `scf_soscf_auto_factor`). DIIS's subspace is cleared
on handoff, since its stored history predates the orbital rotations SOSCF just
applied. ROHF uses the same `SoscfWindow` machinery with `OrbitalHessian::rohf`
(`src/scf/scf.cpp`).

Run to full, unbounded convergence with no DIIS handoff at all, SOSCF does
reach the same energy as DIIS — but the practical, transient-window default
converges faster on the systems it has been checked against, so pure SOSCF
is a correctness fallback rather than the recommended mode.

#### UHF: the Same Newton Step, One Per Spin Channel

The unrestricted case reuses the augmented-Hessian solver and the Cayley
map unchanged; the only structural change is that the orbital gradient and
Hessian are now two coupled blocks. The rotation matrix splits into a
\(\boldsymbol\kappa^\alpha\) and a \(\boldsymbol\kappa^\beta\), the gradient
is \((g^\alpha_{ai}, g^\beta_{ai}) = (F^{\text{MO},\alpha}_{ai},
F^{\text{MO},\beta}_{ai})\) packed into one vector, and the Hessian is the
coupled \(\alpha/\beta\) CPHF operator the UMP2 Z-vector equations use
(`OrbitalHessian::uhf`), applied directly by the augmented-Hessian solver.
(It was first a dense matrix built one column per Fock build; the solver
only ever needs its action, so no matrix is formed now.) One shared step vector comes back from
the solver; it is unpacked into \(\boldsymbol\kappa^\alpha\) and
\(\boldsymbol\kappa^\beta\) and `apply_orbital_rotation` is called once per
spin channel (the same helper, not a forked copy).

Two things had to be measured rather than assumed. First, the
UHF gradient/Hessian scale: finite-differencing the UHF orbital Hessian
against the true \(E(\boldsymbol\kappa)\) over a full sweep of every
occupied-virtual direction gives a clean, universal
\(g_{\text{FD}}/g_{\text{used}} = 2\) — *not* the factor of 4 that appears
in RHF's Hessian formula from the Coulomb term's prefactor. Because a
Newton step depends only on the ratio \(g/H\), and \(H_{\text{true}} =
2\,\mathbf A\) matches, using the unscaled \(\mathbf g = \mathbf F^{\text{MO}}\)
against the unscaled \(\mathbf A\) still reproduces the true step — the same
conclusion as RHF, at a different constant. Second, the level shift: UHF's
loop can stage a level-shifted Fock before diagonalizing, and the SOSCF
gradient reads the *unshifted* Fock, so running both at once would silently
ignore the user's level-shift request. Planck makes them mutually exclusive
in code — requesting SOSCF with `level_shift > 0` simply keeps DIIS.

`docs/SOSCF_UHF.md` records the full derivation and the finite-difference
sweep.

#### DFT: the Hessian Has No Single Matrix

For Kohn-Sham DFT there is no single two-electron operator to apply — the KS
orbital Hessian is assembled from up to four pieces every time it acts on a
trial vector \(\mathbf x\):
\[
(\mathbf H\,\mathbf x)_{ai} =
    (\varepsilon_a - \varepsilon_i)\,x_{ai}
    \;+\; \big[\delta J(\delta P)\big]^{\text{MO}}_{ai}
    \;-\; \tfrac12\big[c_{fr}\,\delta K(\delta P) + c_{sr}\,\delta K^{SR}_\omega(\delta P)\big]^{\text{MO}}_{ai}
    \;+\; \big[\delta V_{xc}(\delta P)\big]^{\text{MO}}_{ai}.
\]
The first term is the orbital-energy difference (pure bookkeeping). The
second is the Coulomb response: \(J\) is linear in the density, so
\(\delta J(\delta P)\) is just the ordinary memory-direct Coulomb build
called on the *trial* density \(\delta P\) instead of the SCF density — no
new code. The third term exists only for hybrids and is the same kind of
object: exact exchange is linear in the density too, so its response is the
direct exchange build (`_compute_2e_k_direct` / `_compute_2e_k_uhf_direct`)
on \(\delta P\), with full-range and short-range (erfc) pieces weighted by
the functional's own coefficients, exactly as in the SCF Fock build. That
covers global hybrids (B3LYP, PBE0) and range-separated ones (HSE06) in both
RKS and UKS. The fourth term is the one that needed real work.

\(\delta V_{xc}\) is the directional derivative of the XC potential — the
XC *kernel* \(f_{xc} = \delta^2 E_{xc}/\delta\rho^2\) contracted against
the trial response density \(\delta\rho\) (and \(\delta\nabla\rho\) for a
GGA) on the grid. libxc exposes analytic second derivatives
(`xc_lda_fxc` / `xc_gga_fxc`), but Planck's wrapper had only ever called
the first-derivative `exc_vxc` family. Wiring `f_{xc}` through and deriving
the grid contraction — for a GGA it is a three-term chain rule, and the
term most easily dropped comes from \(\nabla\rho\) itself being an argument
of the existing gradient-coupling factor — is a genuine derivation, not a
port. Each term was checked point-by-point against a finite-difference
kernel (the same one TDDFT uses), and once end-to-end against PySCF's own
`nr_rks_fxc`. `docs/DFT_ANALYTIC_FXC_HESSIAN.md` covers the algebra;
`docs/SOSCF_DFT.md` covers wiring it into the RKS and UKS loops.

Two teaching points fall out of this. **The right identity to test the
Hessian against is not the obvious one.** The naive check
\(\text{Tr}(\delta P\cdot\delta V_{xc}) = \partial^2 E_{xc}/\partial\kappa^2\)
is *wrong* — it is missing a term, because the Cayley transform is
nonlinear in \(\boldsymbol\kappa\), so \(P(\boldsymbol\kappa)\) has
curvature (\(d^2P/d\kappa^2 \neq 0\)) and that curvature contracted against
the ground-state \(V_{xc}\) is a real, separate contribution. It is exactly
the orbital-energy-difference term every Newton/CPHF formulation already
carries. The lesson: verify the *fully composed* \(\mathbf H\cdot\mathbf x\)
against a finite difference of the *total* energy, never one piece of it
against a piece of the energy. **And the relative scale of the pieces is
part of the contract.** In the closed-shell parametrization the kernel
response enters at twice the weight of the diagonal term. An earlier version
applied a single overall factor that under-weighted it by half, and RKS
SOSCF with PBE or LDA still converged, but only *linearly*: a wrong Hessian
still gives a descent direction, so the energy alone does not expose it, and
only the convergence rate does. PCM and SAO symmetry blocking are the two
remaining exclusions. Requesting SOSCF with either prints a one-line warning
and keeps DIIS, because the reaction-field response and the block-diagonal
response are not wired in.

On wall-clock: ground-state density and libxc \(f_{xc}\) evaluation are
computed once per Newton step (\(O(1)\) libxc calls), while each Krylov
iteration performs one grid contraction pass (`apply(dp)`) over the screened AO
blocks — \(O(N_{\text{Krylov}})\) grid passes with \(O(1)\) libxc evaluations,
versus \(O(n_{\text{occ}} n_{\text{virt}})\) grid passes to build a
finite-difference kernel once. For UKS this is a measured 3–5× per-Newton-
step win at every size tested; for RKS it is roughly break-even at the
modest sizes measured, because the real Krylov iteration counts sit right
at the crossover.

---

## 8. Symmetry

This chapter mixes two scopes. The basic point-group and projection-operator
ideas are general quantum-chemistry theory. The later sections on monomial D2h
screening, full-group petite lists, metric-correct spherical operation
matrices, and the exact density covariance requirement describe the particular
symmetry machinery used in Planck's integral and direct-SCF implementations.

### Point Group Detection

Symmetry detection identifies the molecular point group from the nuclear geometry
and reorients the molecule into a standard frame — the principal rotation axis
along \(z\), secondary elements aligned by convention. All subsequent symmetry
constructions (orbital adaptation, irrep labels, integral reduction) use this
standard-orientation geometry so that the symmetry operations have their canonical
matrix forms.

### Symmetry-Adapted Orbitals (SAO Basis)

For a non-trivial point group the Fock matrix becomes block-diagonal when the AO
basis is replaced by symmetry-adapted orbitals (SAOs) — fixed linear combinations
of AOs that each transform as a single irreducible representation (irrep). Because
the Fock operator is totally symmetric, it cannot couple SAOs of different irreps,
so the matrix breaks into one block per irrep.

The SAOs are constructed with the irrep projection operator
\[
   \hat P^{(\Gamma)} = \frac{d_\Gamma}{h} \sum_{R} \chi^{(\Gamma)}(R)^* \,\hat R ,
\]
where \(h\) is the group order, \(d_\Gamma\) the dimension of irrep \(\Gamma\),
and \(\chi^{(\Gamma)}(R)\) its character for operation \(R\). Applying
\(\hat P^{(\Gamma)}\) to each AO yields trial vectors lying in the irrep-\(\Gamma\)
subspace; orthonormalizing them (against the overlap metric) gives the SAOs of that
irrep. Standard practice — adopted here — works in the largest **Abelian** subgroup
with only one-dimensional irreps (at most D\(_{2h}\)), so every SAO carries a
unique, unambiguous irrep label.

Collecting the SAOs as columns of a unitary transformation \(\mathbf U\) and
transforming the Fock and overlap matrices into this basis block-diagonalizes both.
Diagonalizing each block independently reduces the \(O(n_b^3)\) cost of a single
\(n_b\)-dimensional diagonalization to \(\sum_g O(n_g^3)\), where \(n_g\) is the
number of SAOs in irrep \(g\).

### MO Irrep Assignment

After convergence each molecular orbital is labeled by the irrep it transforms as.
For each operation \(R\), how the AO basis maps onto itself defines an AO
representation matrix \(\mathbf D_R\) (a signed permutation matrix in Abelian
groups when atoms permute, or a dense matrix in general), and in the
non-orthonormal AO basis the character an MO presents under \(R\) is
\[
   \chi_i(R) = \mathbf c_i^{\mathsf T} \mathbf S \mathbf D_R \mathbf c_i.
\]
In Planck (`HartreeFock::Symmetry::assign_mo_symmetry` in
`src/symmetry/mo_symmetry.cpp`), finite point groups transform Cartesian MOs to
real spherical harmonics (via `cart_to_sph_block`, skipped if already in
spherical mode), register the basis with `libmsym`, and delegate irrep
projection to `msymSymmetrySpeciesComponents` on the largest Abelian subgroup.
Linear molecules (`C∞v`/`D∞h`, `assign_mo_symmetry_linear`) explicitly build
\(\mathbf S \mathbf D_R\) and evaluate \(\mathbf c_i^{\mathsf T}(\mathbf S \mathbf D_R)\mathbf c_i\).

### Integral Symmetry Reduction (Coordinate-Axis Subgroup)

Symmetry can also cut the cost of building the two-electron integrals, not just the
diagonalization. The simplest version exploits the coordinate-axis reflections of
D\(_{2h}\): the seven sign-flip operations
\(\{(-1,1,1),(1,-1,1),(1,1,-1),(-1,-1,1),(-1,1,-1),(1,-1,-1),(-1,-1,-1)\}\) that are
genuine symmetries of the molecule. Under any such reflection a Cartesian Gaussian
\(x^{l_x} y^{l_y} z^{l_z} e^{-\alpha r^2}\) maps to \(\pm 1\) times the
corresponding Gaussian on the symmetry-equivalent atom — no mixing of Cartesian
components occurs. Each operation is thus a *monomial* map of the AO basis: a
permutation of basis functions together with a \(\pm 1\) phase, exact for every
angular momentum.

Two-electron integrals related by such an operation are equal, so only one member
of each symmetry orbit need be computed and the rest filled in by permutation and
sign. This is the lightest-weight integral reduction; its reach is exactly
D\(_{2h}\), for the algebraic reason explained next.

The saving is not always the group order. An orbit has
\(|G|/|\mathrm{Stab}|\) members, and an operation that fixes every atom (the
mirror plane of a planar molecule, for instance) is in every stabilizer. So
planar naphthalene's eight operations make orbits of at most four. The
missing factor reappears as integrals forced to zero by sign; see "Symmetry
inside the fused loop" in §9.

### Planck's Full Point-Group ERI Reduction

The coordinate-axis-reflection scheme above is limited to D\(_{2h}\). The reason is
algebraic: a reflection through a coordinate plane sends a Cartesian Gaussian
\(x^{l_x}y^{l_y}z^{l_z}\) to \(\pm 1\) times the *same* function on an equivalent
atom — a *monomial* map (one basis function to one basis function, with a sign).
A general operation (\(C_3\), \(C_4\), a diagonal mirror \(\sigma_d\), \(S_4\),
\(\dots\)) instead sends a Cartesian Gaussian to a *linear combination* of basis
functions, which a single permutation-with-sign cannot express. Molecules of
higher symmetry (\(C_{3v}\), \(D_{3h}\), \(T_d\), \(O_h\), \(\dots\)) therefore
only realize their D\(_{2h}\) subgroup's worth of savings under the monomial
scheme. The full point-group reduction removes this restriction. It rests on three
ideas.

**1. The AO representation of the group.** Each symmetry operation \(R\) acts on
the AO basis as a linear map. Collecting its coefficients gives a dense
\(n_b \times n_b\) matrix \(\mathbf O_R\),
\[
  \chi_\mu \;\xrightarrow{\;R\;}\; \sum_\nu (\mathbf O_R)_{\nu\mu}\,\chi_\nu ,
\]
which forms a (generally reducible) representation of the point group, closed under
multiplication. For D\(_{2h}\) the \(\mathbf O_R\) happen to be signed permutations;
for the full group they are genuinely dense — the single generalization that unlocks
everything below.

A subtlety that matters in the Cartesian basis: \(\mathbf O_R\) is **metric-orthogonal**
but not, in general, plain-orthogonal. The spatial operation is orthogonal, so it
preserves overlaps, which is the statement
\(\mathbf O_R^{\mathsf T}\mathbf S\,\mathbf O_R = \mathbf S\) (with \(\mathbf S\) the AO
overlap). Only when the basis is *orthonormal* (\(\mathbf S = \mathbf I\)) does this
reduce to \(\mathbf O_R^{\mathsf T}\mathbf O_R = \mathbf I\). Cartesian \(s\) and \(p\)
functions are effectively orthonormal within a shell, so their \(\mathbf O_R\) *is*
orthogonal; but Cartesian \(d\) and higher functions are a non-orthonormal, reducible
set (e.g. \(\langle x^2|y^2\rangle \neq 0\); the trace \(x^2+y^2+z^2\) is an \(s\)-like
contaminant), so a genuine rotation mixes them with a non-identity metric and
\(\mathbf O_R^{\mathsf T}\mathbf O_R \neq \mathbf I\). Keeping the distinction between
the metric-orthogonal and plain-orthogonal cases is essential below — assuming plain
orthogonality silently corrupts the density contract for \(d\)-and-higher bases.

**2. The petite list.** The two-electron integrals \((\mu\nu|\lambda\sigma)\)
inherit the group's symmetry: applying \(R\) to all four indices leaves the
integral's value unchanged. Combined with the ordinary 8-fold permutational
symmetry of \((\mu\nu|\lambda\sigma)\), this partitions all shell quartets into
*orbits* of mutually equal integrals. Only one representative per orbit needs to be
evaluated — the **petite list**. Choosing the lexicographically smallest member of
each orbit as its representative gives a deterministic, non-overlapping selection.
The representatives are a small fraction of all quartets, and this is where the
integral *compute* is saved, by up to a factor of the group order \(|G|\).

**3. Skeleton Fock and symmetrization.** Building a Fock matrix from the
representatives alone gives a **skeleton** Fock \(\mathbf F_{\text{skel}}\) — it is
missing the contributions of every skipped (symmetry-equivalent) quartet. Those are
restored by *projecting onto the totally-symmetric component* of the group
(the Dupuis–King construction):
\[
  \mathbf F \;=\; \frac{1}{|G|}\sum_{R}\mathbf O_R^{\mathsf T}\,
                 \mathbf F_{\text{skel}}\,\mathbf O_R .
\]
This group average is a projector: it leaves a group-invariant matrix unchanged (a
fixed point) and applying it twice gives the same result (idempotent). With the
representative weighted by the size of its orbit, the projection reproduces the
full Fock matrix exactly — the skipped integrals re-enter through the averaging
rather than being recomputed.

**The symmetry-adapted-density requirement (covariant vs contravariant).** The
construction
\(\mathbf F = \tfrac{1}{|G|}\sum_R \mathbf O_R^{\mathsf T}\mathbf F_{\text{skel}}\mathbf O_R\)
reproduces \(\mathbf F(\mathbf P)\) **only when the density itself is
symmetry-adapted**. But "symmetry-adapted" means different things for an operator and
for a density, and the difference is invisible until \(d\) functions appear. A matrix
of a symmetric *operator* — the overlap \(\mathbf S\), the core Hamiltonian, the Fock
\(\mathbf F\) — is **covariant**: it transforms as
\(\mathbf O_R^{\mathsf T}\mathbf F\,\mathbf O_R = \mathbf F\). The **density**
\(\mathbf P\), which contracts against integrals as
\(\sum_{\lambda\sigma}\mathbf P_{\lambda\sigma}(\mu\nu|\lambda\sigma)\), is the dual
object and transforms **contravariantly**:
\[
  \mathbf O_R\,\mathbf P\,\mathbf O_R^{\mathsf T} \;=\; \mathbf P .
\]
For orthogonal \(\mathbf O_R\) (i.e. \(s,p\) shells) \(\mathbf O_R^{\mathsf T}=\mathbf O_R^{-1}\)
and the two laws coincide, which is why the distinction never surfaces in an
\(s,p\) basis. For Cartesian \(d\) and higher under a non-monomial operation
(\(C_3\), \(S_4\), \(\dots\)) the two laws genuinely differ, and only the
contravariant one is the correct density contract — checking or projecting a density
with the covariant operator law there wrongly rejects a perfectly symmetric density.

Working in the symmetry-adapted orbital basis guarantees the (contravariant)
requirement: every occupied MO is symmetry-pure, so the density
\(\mathbf P = 2\,\mathbf C_{\text{occ}}\mathbf C_{\text{occ}}^{\mathsf T}\) satisfies
\(\mathbf O_R\,\mathbf P\,\mathbf O_R^{\mathsf T}=\mathbf P\) by construction. Given
such a \(\mathbf P\), the Coulomb/exchange build is a symmetric operator, so the
skeleton Fock obeys the covariant law and the
\(\tfrac{1}{|G|}\sum_R\mathbf O_R^{\mathsf T}(\cdot)\mathbf O_R\) projection restores
it exactly. The reduction is therefore used together with SAO blocking; a converged
SCF in that basis stays in the symmetric subspace throughout. Because the full
group contains its D\(_{2h}\) subgroup, this reduction subsumes the
coordinate-axis scheme on the full-symmetry HF path (though the lightweight
coordinate-axis scheme `update_integral_symmetry` in
`src/symmetry/integral_symmetry.cpp` remains active for 1e integrals,
conventional ERI builds, DFT, and direct Fock builds above `_threshold`, as
noted below).

The same petite-list and symmetrization arguments are independent of which integral
recurrence evaluates the representative quartets, so they apply equally to the
Obara–Saika and Rys engines.

The petite-list loop carries the same two performance optimizations as the ordinary
direct Fock build: it is parallelized over the representative pair-quartets with
OpenMP, and each surviving quartet is Schwarz-screened
(\(Q(i,j)\,Q(k,l) < \epsilon_{ERI}\), §9) before its integral is evaluated. Both are
value-neutral — the Schwarz bound is symmetry-invariant, so screening a representative
screens its whole orbit, and the orbit slots written by distinct representatives are
disjoint, so the parallel scatter needs only same-value atomic stores.

**Where the skeleton is used, and what happens above it.** The skeleton ERI
is a dense \(n_b^4\) array. It is density-independent, so when it fits it is
built once and reused every iteration, which makes each iteration a cheap
contraction. Planck *persists* it when \(n_b \le\) `threshold` (default 100).
Below that line it is 6–19× cheaper per iteration than a fused direct build:

| molecule | \(n_b\) | full group, persisted | fused, no symmetry |
|---|---|---|---|
| H₂O / cc-pVDZ (\(C_{2v}\)) | 25 | 0.047 s once + 0.0004 s/iter | 0.0075 s/iter |
| NH₃ / 6-31G\* (\(C_{3v}\)) | 21 | 0.017 s once + 0.0003 s/iter | 0.0024 s/iter |
| CH₄ / cc-pVDZ (\(T_d\)) | 35 | 0.054 s once + 0.0016 s/iter | 0.018 s/iter |

Above the threshold, an earlier version rebuilt the \(n_b^4\) skeleton every
iteration, and the result was slower than no symmetry at all. Now those runs
take the fused direct build (§9) with signed operations instead. The
operations Planck builds from coordinate-axis flips form the largest
\(D_{2h}\) subgroup of the point group. A density that is symmetric under the
full group is symmetric under any subgroup, which is all the fused loop's
skeleton scheme needs. RHF, `scf_mode direct`, one thread, whole SCF:

| molecule | \(n_b\) | no symmetry | skeleton rebuilt every iteration | fused with the \(D_{2h}\) subgroup | full group, persisted (`threshold 200`) |
|---|---|---|---|---|---|
| benzene / 6-31G\* (\(D_{6h}\)) | 102 | 13.7 s | 17.7 s | **4.08 s** | 3.0 s, 866 MB |
| naphthalene / 6-31G (\(D_{2h}\)) | 106 | 21.3 s | 66.6 s | **6.35 s** | 7.3 s |

Benzene uses only 8 of its 24 operations on the fused path, yet lands within
1.4× of the persisted full-group path without its \(n_b^4\) memory.

Two smaller fixes make the path behave:

- **Auto means HGP here.** The skeleton loops have no Auto mode of their own,
  so `engine auto` used to fall through to per-component OS. It now resolves
  to HGP, the faster per-component engine on this path (1.07–1.12× per
  skeleton build).
- **Do not project the SAD guess.** The raw SAD density is invariant under
  the group, but the idempotent guess built from it was not: keeping the top
  \(n_\text{occ}\) natural orbitals splits a degenerate set at the cutoff, and
  full-symmetry SCF aborted on it (\(C_{3v}\) NH₃, \(D_{6h}\) benzene). The
  first fix averaged the guess over the group,
  \(\mathbf P \leftarrow \tfrac{1}{|G|}\sum_R \mathbf O_R \mathbf P
  \mathbf O_R^{\mathsf T}\). The guess is now the raw density scaled to the
  electron count (§6, "Why the SAD guess is not made idempotent"), which is
  symmetric by construction, and the averaging step is gone.

### Planck's Spherical-Harmonic Full-Symmetry Path

The reduction above is engine-Cartesian: the integral primitives, the petite list, and
the skeleton ERI are all built in the Cartesian-Gaussian basis. In a spherical-harmonic
run (§ "Spherical Harmonic Basis Functions") the SCF instead works in the
real-spherical AO basis, related to the Cartesian one by the fixed block-diagonal
transform \(\mathbf C\) (`_cart_to_sph`, shape \([n_{\text{sph}}\times n_{\text{cart}}]\),
which also *discards* the \(r^2\)-contamination subspace of each \(L\ge 2\) shell). Two
things must be expressed in that working basis: the operation matrices \(\mathbf O_R\),
and the Fock build itself.

**The operation matrices.** A natural-looking guess is the similarity
\(\mathbf O_R^{\text{sph}} = \mathbf C\,\mathbf O_R^{\text{cart}}\,\mathbf C^{+}\) with
\(\mathbf C^{+}\) the Moore–Penrose pseudoinverse (\(\mathbf C\,\mathbf C^{+}=\mathbf I\)).
This is **wrong** for \(d\) and higher shells. It is a valid *abstract* group
representation — it is closed under multiplication and is even orthogonal — so it
passes orthogonality and closure checks, yet it is **not the physical AO transform**:
it fails the acid test \(\mathbf O_R^{\mathsf T}\mathbf S_{\text{sph}}\mathbf O_R =
\mathbf S_{\text{sph}}\) that every true representation of a symmetric one-electron
operator must satisfy. The defect is the missing metric: \(\mathbf C^{+}\) satisfies
\(\mathbf C\,\mathbf C^{+}=\mathbf I\) but \(\mathbf C^{+}\mathbf C\neq\mathbf I\), and a
representation transform must respect the overlap, not the Euclidean inner product.

Deriving the coefficients of a transformed spherical AO in a non-orthonormal basis
(coefficients are \(\mathbf S^{-1}\langle\chi\,|\,\cdot\rangle\), and
\(\langle\chi^{\text{sph}}_q\,|\,R\,\chi^{\text{sph}}_p\rangle =
(\mathbf C\,\mathbf S_{\text{cart}}\,\mathbf O_R^{\text{cart}}\,\mathbf C^{\mathsf T})_{qp}\))
gives the **metric-correct** spherical representation:
\[
  \mathbf O_R^{\text{sph}}
  \;=\;
  \mathbf S_{\text{sph}}^{-1}\,
  \bigl(\mathbf C\,\mathbf S_{\text{cart}}\,\mathbf O_R^{\text{cart}}\,\mathbf C^{\mathsf T}\bigr),
  \qquad
  \mathbf S_{\text{sph}} = \mathbf C\,\mathbf S_{\text{cart}}\,\mathbf C^{\mathsf T},
\]
which passes the acid test to machine precision. Note that
\(\mathbf O_R^{\text{sph}}\) is metric-orthogonal but **not** plain-orthogonal: even
in the spherical basis the same-\(L\) shells of a contracted set are radially
non-orthonormal, so the covariant/contravariant distinction (above) persists exactly
as it does for Cartesian \(d\). The acid test — not orthogonality or closure — is the
check that distinguishes the physical representation; the same construction is used for
both the symmetry-adapted-orbital projector and the full-group ERI reduction so the two
agree on what "symmetry-adapted" means.

**The Fock build.** The skeleton ERI is still accumulated over Cartesian quartets (the
engine is Cartesian); the resulting skeleton tensor is transformed to the spherical AO
basis with \(\mathbf C\), contracted with the spherical density, and symmetrized with
the spherical \(\mathbf O_R^{\text{sph}}\). For a converged SCF whose ground state is
totally symmetric the spherical density satisfies the contravariant contract by
construction, and the spherical Fock reproduces the no-symmetry spherical Fock to
\(\sim 10^{-15}\). (Systems whose ground state genuinely breaks the point group via a
partially-occupied degenerate frontier are outside this scheme's remit — forcing a
symmetric density would select a higher, non-variational solution — and run on the
ordinary path instead.)

### Planck Convention: A Single Atom Is K\(_h\)

A lone atom has the full spherical symmetry group K\(_h\) (the three-dimensional
rotation–reflection group \(O(3)\)). A point-group detector that derives the group
from the geometry's symmetry operations cannot find this for a single atom: a lone
point at the origin admits a continuum of operations and so generates no finite
operation list, and many detectors report the trivial group \(C_1\) as a result.
Planck recognizes the case directly — a single-atom system is labeled K\(_h\) and
centered at the origin. K\(_h\) is a continuous group with no finite operation
list, and a one-atom system has no symmetry-equivalent atoms to reduce integrals
over, so — like the linear groups \(C_{\infty v}\) and \(D_{\infty h}\) — it is
reported as the point group but is not used by the finite-group SAO-blocking or
ERI-reduction machinery.

---

## 9. The Obara-Saika Integral Engine

The Obara-Saika (OS) recursion is a standard workhorse for Gaussian-basis
integrals. One-electron overlap, kinetic, nuclear-attraction, multipole, and
derivative integrals are all naturally expressed in this framework, and
two-electron integrals can also be built with OS recurrences. In hybrid
integral engines it commonly serves as the low-angular-momentum path, with
alternative schemes such as Rys quadrature taking over for higher angular
momentum.

### Overlap Integral

The one-dimensional OS overlap table \(S(l_A, l_B)\) is seeded at
\(S(0,0) = 1\) (the Gaussian prefactor is applied by the caller), where
\(\zeta = \alpha + \beta\) and \(\mu = \alpha\beta/\zeta\). The full
\(l_A \times l_B\) table is built in three phases.

*Phase 1 — A-column* \((l_B = 0)\): increment angular momentum on center A
with \(l_B\) fixed at zero:

\[
S(l_A+1,\,0) = (P_x - A_x)\,S(l_A,\,0) + \frac{l_A}{2\zeta}\,S(l_A-1,\,0)
\]

*Phase 2 — B-row* \((l_A = 0)\): increment angular momentum on center B
with \(l_A\) fixed at zero:

\[
S(0,\,l_B+1) = (P_x - B_x)\,S(0,\,l_B) + \frac{l_B}{2\zeta}\,S(0,\,l_B-1)
\]

*Phase 3 — full table* \((l_A > 0,\; l_B > 0)\): fill remaining entries using
the general A-increment, which now has a non-zero \(l_B\) coupling term:

\[
S(l_A+1,\,l_B) = (P_x - A_x)\,S(l_A,\,l_B)
               + \frac{l_A}{2\zeta}\,S(l_A-1,\,l_B)
               + \frac{l_B}{2\zeta}\,S(l_A,\,l_B-1)
\]

The symmetric B-increment (not used in the main table fill but structurally
identical with \(A \leftrightarrow B\)) is:

\[
S(l_A,\,l_B+1) = (P_x - B_x)\,S(l_A,\,l_B)
               + \frac{l_B}{2\zeta}\,S(l_A,\,l_B-1)
               + \frac{l_A}{2\zeta}\,S(l_A-1,\,l_B)
\]

The two recursions differ only in the first term (\(P_x - A_x\) vs
\(P_x - B_x\)); the remainder terms are identical. The 3D overlap is a product
of three independent 1D tables. One-electron kinetic integrals are built from
the same recurrence data through the kinetic-energy relation:

\[
T(l_A, l_B) = \frac{\beta(2l_B+3)}{1}\,S(l_A,l_B)
            - 2\beta^2 \,S(l_A, l_B+2)
            - \frac{l_B(l_B-1)}{2}\,S(l_A, l_B-2)
\]

The final overlap and kinetic integrals are then assembled shell-pair by
shell-pair into the \(n_b \times n_b\) matrices \(S\) and \(T\).

### Nuclear Attraction Integral

The nuclear attraction integral requires the Boys function:

\[
V_{\mu\nu} = -\sum_C Z_C \langle \chi_\mu | |\mathbf r - \mathbf C|^{-1} | \chi_\nu \rangle
\]

Evaluation uses the Obara-Saika vertical recursion involving auxiliary integrals
\([0|0]^{(m)}\):

\[
[0|0]^{(m)} = \frac{2\pi}{\zeta}\, e^{-\mu R_{AB}^2}\, F_m(\zeta R_{PC}^2)
\]

where \(F_m\) is the \(m\)-th order Boys function:

\[
F_m(t) = \int_0^1 u^{2m} e^{-t u^2}\, du
\]

For large \(t\), the Boys function is computed via the asymptotic expansion
\(F_m(t) \approx (2m-1)!!/(2t)^{m+1}\sqrt{\pi/t}\). For small \(t\), a
Taylor series, polynomial approximation, or tabulated interpolation is
typically used.

**Precision has to be relative, at every order.** \(F_m(t)\) spans many
orders of magnitude: it falls steeply with \(m\) at large \(t\). Any
evaluation scheme whose error is fixed in *absolute* terms keeps few
significant digits exactly where high-angular-momentum integrals need them.
Planck's Boys core had such a defect until v1.2.1: high-order values came
back with too few digits over part of the argument range. That put errors
of up to 7e-6 into pure-f integrals (cc-pVTZ), growing with \(L\). Every
cross-engine gate stayed green, because OS, HGP and the closed forms all
share the same Boys function and agreed with each other. It was found by
comparing against an independent code (libcint), and localized by Planck's
own Rys engine, which uses quadrature roots instead of the Boys function and
matched libcint to 2e-16. Two rules follow:
- Test a special function against a high-precision reference (mpmath) at
  every order and argument range in use, as a relative error.
- Cross-engine agreement only proves something when the engines don't share
  the code being tested.

The vertical recursion for nuclear attraction auxiliary integrals:

\[
(a+1_i|0)^{(m)} = (P_i - A_i)(a|0)^{(m)} - (P_i - C_i)(a|0)^{(m+1)}
+ \frac{a_i}{2\zeta}\left[(a-1_i|0)^{(m)} - (a-1_i|0)^{(m+1)}\right]
\]

seeds at \([0|0]^{(m)}\) and builds up angular momentum.

**An implementation note on cost.** This recursion is evaluated once per
primitive pair, per nucleus (or point charge), per AO component, so whatever
it does per call is multiplied many times over. Planck's
`_os_nuclear_primitive` used to declare its table as a fixed
`double V[13][13][13][14] = {}`, sized for the largest angular momentum.
That is a 246 KB zero-fill on every call, even for an s–s pair. On 12 waters
in 6-31G\* this made the nuclear-attraction matrix take 2.4 s of a 5.6 s
RHF. Every entry the recurrence reads it has written first, so the
initializer was simply dropped: same arithmetic, bitwise-identical results,
and setup fell to 0.05 s. PCM evaluates the same primitive at every cavity
point on every iteration, so it gained the same way. The general rule is
**never clear a worst-case-sized buffer in a per-primitive routine**: clear
the extent you use, or prove the reads are covered by writes.

### Effective Core Potentials

From Rb onward the def2 basis sets do not describe the core electrons at all.
They replace them with an **effective core potential** (ECP): a one-electron
operator that mimics the core's repulsion and the orthogonality constraint it
imposes on valence orbitals, and that carries scalar-relativistic effects fitted
into it. Iodine in def2-SVP keeps 25 of its 53 electrons; the other 28 are an
operator.

**Bookkeeping first.** Removing \(n_\text{core}\) electrons from atom \(A\)
means every physical term sees a nucleus of charge \(Z_A - n_\text{core}\):
nuclear attraction, nuclear repulsion, the electron count, multipole moments,
the PCM nuclear potential. Planck routes all of them through
`Molecule::nuclear_charge(a)`, which returns \(Z - n_\text{core}\) (and 0 for a
ghost atom). \(Z\) itself is still read for element lookups: which basis block
to load, atomic masses, covalent radii. Mixing the two up is silent: the SCF
converges, to the wrong molecule.

#### The semilocal form

An ECP on centre \(C\) is a **local** part plus angular-momentum
**projectors**:

\[
\hat U = U_L(r) + \sum_{l=0}^{L-1}\sum_{m=-l}^{l} |lm\rangle\,\big[U_l(r) - U_L(r)\big]\,\langle lm|,
\qquad r = |\mathbf r - \mathbf C|
\]

where \(|lm\rangle\langle lm|\) projects onto angular momentum \(l\) **about
\(C\)**. Each radial function is a short sum of Gaussians with a power of
\(r\):

\[
U(r) = \sum_k d_k\, r^{\,n_k - 2}\, e^{-\zeta_k r^2}.
\]

Two conventions in the Gaussian94 file format are easy to get wrong:
- the file writes \(n_k\), and the power is \(n_k - 2\);
- after the local channel (written first, labelled e.g. `f potential` for
  \(L = 3\)), the channels `s-f`, `p-f`, ... already hold the **differences**
  \(U_l - U_L\), not \(U_l\).

The matrix \(U_{\mu\nu} = \langle\chi_\mu|\hat U|\chi_\nu\rangle\) has two
kinds of integral:
- **Type 1** (local): \(\int \chi_\mu \chi_\nu U_L(r)\,d\mathbf r\), an
  ordinary three-centre integral with an unusual radial weight.
- **Type 2** (semilocal): \(\sum_m \int r^2\, [U_l - U_L](r)\,
  \big[\int \chi_\mu Y_{lm}\,d\Omega\big]\big[\int \chi_\nu Y_{lm}\,d\Omega\big]\,dr\).
  A Gaussian centred away from \(C\) has to be expanded in spherical
  harmonics about \(C\) (which brings in modified spherical Bessel functions
  \(i_\lambda(2\alpha|\mathbf A - \mathbf C|\,r)\)) before it can be projected,
  and the radial integral is done by quadrature.

Type 2 is the hard part, so Planck does not implement either type itself.
It uses **libecpint** (MIT), fetched and built as an `ExternalProject`.

#### Planck's ECP path

Parsing (`src/basis/gbs_parser.cpp`) reads raw per-element `GbsEcp` records
into `GbsFile::ecps`, and basis assembly (`src/basis/gaussian.cpp`,
`make_ecp_potential`) instantiates one `ECPPotential` per non-ghost atom on
`Basis::_ecps`: centre, core count, `_local` (\(U_L\)) and `_semilocal[l]`
(\(U_l - U_L\)), with each term's \(n\) kept as written.
`Calculator::sync_ecp_core_electrons()` then copies the core counts onto the
`Molecule`, which is what makes `nuclear_charge()` return \(Z - n_\text{core}\).

`HartreeFock::ECP::_compute_ecp` (`src/integrals/ecp.cpp`) builds the
Cartesian AO matrix. Three things have to line up with libecpint:
- **Channels.** libecpint treats the channel with the largest \(l\) as local,
  so \(U_L\) goes in tagged \(l = L\). It takes \(n\) in the file convention.
- **Normalization.** libecpint integrates exactly the coefficients it is
  given against bare monomials \(x^i y^j z^k e^{-\alpha r^2}\). Planck's AO is
  `_component_norm` \(\times \sum_p (c_p N_c) N_p\, x^i y^j z^k e^{-\alpha_p r^2}\)
  (§4), so the code passes \((c_p N_c) N_p\) as the coefficient and applies
  `_component_norm` to each matrix element afterwards.
- **Order.** Both enumerate Cartesian components as \(xx, xy, xz, yy, yz,
  zz\), so a shell block copies straight across.

The ECP enters the SCF through one function. `_compute_potential`
(`src/integrals/base.h`) returns \(\mathbf V_{ne} + \mathbf U\), and every
place that builds \(\mathbf H_\text{core}\) calls it: both HF driver paths,
`rebuild_basis_dependent_state` (so geometry steps inherit it), the DFT
driver, counterpoise fragments, and the SAD atomic calculation. SAD gives each
ECP atom its own ECP and runs it with \(Z - n_\text{core}\) electrons. The
spherical transform needs nothing new: \(\mathbf U\) is a Cartesian one-electron
matrix like \(\mathbf V\), and \(\mathbf C\,\mathbf U\,\mathbf C^\mathsf T\)
lifts it with the rest of \(\mathbf H_\text{core}\).

Full point-group symmetry needs nothing new either. The symmetry skeleton
(§8) only touches the two-electron Fock build; \(\mathbf H_\text{core}\) is
built in full, ECP included.

**Everything else inherits the ECP from \(\mathbf H_\text{core}\) and the
electron count.** MP2, CC, CASSCF, FCIDUMP and Kohn-Sham DFT need no
ECP-specific code. Neither do TDDFT and stability analysis. The new derivative
terms enter gradients and analytic Hessians: \(\mathbf U\) moves with its
centre, so \(\partial E/\partial \mathbf R\) gains
\(\mathrm{tr}(\mathbf D\,\partial\mathbf U/\partial\mathbf R)\)
(`ECP::_compute_ecp_gradient`), CPHF/analytic Hessians use the \(3N\)
first-derivative AO matrices (`ECP::_compute_ecp_first_derivatives`), and the
second-derivative Hessian adds
\(\mathrm{tr}(\mathbf D\,\partial^2\mathbf U/\partial\mathbf R^2)\)
(`ECP::_compute_ecp_hessian`, all in `src/integrals/ecp.cpp`).
`Gradient::one_electron_gradient` adds the gradient term inside the
core-Hamiltonian piece, so every gradient (RHF, UHF, ROHF, RKS, UKS), geometry
optimization, and frequency loop inherits it. Stock libecpint's derivatives
missed finite differences by 4.6e-5 relative on HI/def2-QZVP. Upstream PR #81
fixes them, and `planck-ecp-gradient-fd` pins the fix. A later upstream change
(#78) briefly made a shared `ECPIntegral` unsafe across threads, which upstream
fixed in `libecpint >= 1.1` by keeping scratch in per-thread caches (#82);
Planck now constructs one shared `const libecpint::ECPIntegral` outside each
OpenMP loop in `src/integrals/ecp.cpp`.

#### Validation case study: the electron counts nobody indexed

Step 2 of the ECP work audited every `atomic_numbers[a]` read and switched
the physical ones to `nuclear_charge(a)`. It missed the *sums*. There were
seventeen of them, written as `atomic_numbers.cast<int>().sum()` or as
range-for loops, which match neither a search for indexed reads nor
`for (auto Z`. They counted electrons in the MO printout, the DFT driver,
stability analysis, the RHF response, MP2, CC, FCI, CASSCF and TDDFT. The
worst result had no warning at all: **HI/def2-SVP RMP2 gave
\(E_\text{corr} = -0.00598\) against PySCF's \(-0.14342\)**, 24 times too
small, because MP2 counted iodine's 53 electrons instead of its 25 valence
electrons, so its occupied/virtual split was wrong. All of them now go through
`total_nuclear_charge()`. The lesson: **when a quantity changes meaning,
audit every way the code can spell its use, sums as well as reads.**

#### Validation case study: a six-digit constant

The first comparison of Planck's \(\mathbf V_{ne} + \mathbf U\) against PySCF
(`mol.intor('int1e_nuc') + mol.intor('ECPscalar')`) on HI/def2-SVP missed by
up to 1.9e-7, and only on H–H elements: shells that are both away from the
iodine centre. The SCF energy was 2.3e-8 off. Five eliminations found it:

1. **Which code is wrong?** A third, brute-force answer: put a radial \(\times\)
   Lebedev grid on the iodine centre, evaluate the AOs there, and do the
   local and projector integrals directly. It agreed with PySCF to 12 digits,
   so PySCF was right.
2. **Which channel?** libecpint's local and \(d\) channels matched; the \(s\)
   and \(p\) projectors did not.
3. **Is it quadrature?** No. The answer did not move in any digit when the
   radial grids were quadrupled or the threshold tightened.
4. **Are the pieces right?** libecpint's Bessel table and its Gauss–Chebyshev
   quadrature were each exact to about 1e-14 when tested alone.
5. **What is the shape of the error?** Against an exact one-dimensional
   integral, every off-centre type-2 integral was too large by the same factor,
   \(1 + 2.09\times10^{-6}\), for every exponent and power of \(r\). On-centre
   integrals were exact.

A constant relative factor is a constant. libecpint *generates* its type-2
kernels at build time, and its generator wrote the angular prefactors at
default stream precision: `157.914` for \(16\pi^2 = 157.91367\ldots\), and
\(157.914/16\pi^2 = 1 + 2.09\times10^{-6}\). Planck patched the generator at
fetch time to 17 digits; the fix now comes from upstream PR #81, which
Planck's pin carries. Afterwards HI matches
PySCF to every printed digit and the matrices agree to about 1e-11 relative.

Two rules carry over:
- **When two codes disagree, build a third answer that shares nothing with
  either.** The brute-force integral is slow and crude, but it depends on
  neither library and settled which one was wrong in one run.
- **Look at the shape of an error before its size.** A relative error that is
  the same for every input is a wrong constant, not a numerical method. Code
  generators that print numbers are a classic source of one.

### Two-Electron Repulsion Integrals (ERIs)

The electron repulsion integral over contracted Gaussians:

\[
(\mu\nu|\lambda\sigma) =
\iint \chi_\mu(\mathbf r_1)\chi_\nu(\mathbf r_1)
\frac{1}{r_{12}}
\chi_\lambda(\mathbf r_2)\chi_\sigma(\mathbf r_2)\,
d\mathbf r_1\, d\mathbf r_2
\]

The OS scheme splits ERI evaluation into two stages.

**Vertical Recursion Relation (VRR)**. Starting from the primitive auxiliary
integral:

\[
(ss|ss)^{(m)} = \frac{2\pi^{5/2}}{\zeta\eta\sqrt{\zeta+\eta}}\,
e^{-\mu_{AB} R_{AB}^2 - \mu_{CD} R_{CD}^2}\,
F_m\!\left(\frac{\zeta\eta}{\zeta+\eta} R_{PQ}^2\right)
\]

the VRR first builds angular momentum on bra center A (with the ket still at
zero), then on ket center C. Let δ = ζ + η, ρ = ζη/δ, and
W = (ζP + ηQ)/δ be the weighted Gaussian product center.

*A-side VRR* — increments angular momentum on center A while the ket center C
is held at angular momentum **c** (initially zero):

\[
(a+1_i\,0\,|\,c\,0)^{(m)} =
  (P_i - A_i)\,(a\,0\,|\,c\,0)^{(m)}
+ (W_i - P_i)\,(a\,0\,|\,c\,0)^{(m+1)}
+ \frac{a_i}{2\zeta}\!\left[
    (a{-}1_i\,0\,|\,c\,0)^{(m)}
  - \frac{\rho}{\zeta}(a{-}1_i\,0\,|\,c\,0)^{(m+1)}
  \right]
+ \frac{c_i}{2\delta}\,(a{-}1_i\,0\,|\,c{-}1_i\,0)^{(m+1)}
\]

*C-side VRR* — after the A-side VRR has produced \((a\,0\,|\,0\,0)^{(m)}\),
angular momentum is built on ket center C:

\[
(a\,0\,|\,c+1_i\,0)^{(m)} =
  (Q_i - C_i)\,(a\,0\,|\,c\,0)^{(m)}
+ (W_i - Q_i)\,(a\,0\,|\,c\,0)^{(m+1)}
+ \frac{c_i}{2\eta}\!\left[
    (a\,0\,|\,c{-}1_i\,0)^{(m)}
  - \frac{\rho}{\eta}(a\,0\,|\,c{-}1_i\,0)^{(m+1)}
  \right]
+ \frac{a_i}{2\delta}\,(a{-}1_i\,0\,|\,c{-}1_i\,0)^{(m+1)}
\]

The A-side and C-side recurrences are structurally symmetric: P↔Q, A↔C, ζ↔η.
The cross-coupling term \(a_i/2\delta\) in the C-side VRR is non-zero because
the A-side VRR has already built up nonzero bra angular momentum a by that
point; the analogous \(c_i/2\delta\) term in the A-side VRR is zero when the
A-side is applied first (c = 0 then).

**Horizontal Recursion Relation (HRR)**. After the VRR produces
\((a\,0\,|\,c\,0)\) integrals, angular momentum is transferred to the second
center of each shell-pair without re-running the VRR. The bra transfer (A→B):

\[
(a\,b\,|\,cd) = (a+1_i\,b-1_i\,|\,cd) + (A_i - B_i)\,(a\,b-1_i\,|\,cd)
\]

and the symmetric ket transfer (C→D):

\[
(ab\,|\,c\,d) = (ab\,|\,c+1_i\,d-1_i) + (C_i - D_i)\,(ab\,|\,c\,d-1_i)
\]

Efficient implementations usually reuse the same underlying HRR machinery for
both transfers, applying it first on the bra side and then on the ket side.

**Scratch storage.** The VRR and HRR accumulators are large temporary tensors,
so practical implementations almost always use reusable scratch storage sized
to the angular-momentum extents of the current quartet rather than
preallocating worst-case arrays for every thread.

### Schwarz Screening

Before evaluating a quartet, the Schwarz inequality provides an upper bound:

\[
|(\mu\nu|\lambda\sigma)| \le \sqrt{(\mu\nu|\mu\nu)}\,\sqrt{(\lambda\sigma|\lambda\sigma)}
\]

One typically precomputes the Schwarz table \(Q(i,j) = \sqrt{|(ij|ij)|}\) for
all unique diagonal pairs and skips any quartet where:

\[
Q(i,j) \cdot Q(k,l) < \epsilon_{ERI}
\]

The same criterion can be used in stored-ERI builds, direct Fock builders,
symmetry-reduced quartet loops, and derivative-integral contractions. When
symmetry is exploited, the Schwarz bound is constant across each quartet orbit,
so screening one representative screens the whole orbit.

### Density-Weighted Screening and the Incremental Fock Build

Schwarz bounds the integral, but a Fock build needs the integral **times a
density element**. A quartet contributes to \(\mathbf G\) through
\(D_{\lambda\sigma}(\mu\nu|\lambda\sigma)\) (Coulomb) and
\(D_{\nu\sigma}(\mu\lambda|\nu\sigma)\)-type terms (exchange), so a sharper
test (Häser–Ahlrichs) is

\[
Q_{\mu\nu} Q_{\lambda\sigma}\,
\max\bigl(4|D_{\mu\nu}|, 4|D_{\lambda\sigma}|, |D_{\mu\lambda}|,
|D_{\mu\sigma}|, |D_{\nu\lambda}|, |D_{\nu\sigma}|\bigr) < \epsilon .
\]

With the full density \(\mathbf D = \mathbf P\) this buys little: on water
chains it skips only 4–11 % more work than Schwarz alone. It pays because
\(\mathbf G\) is **linear in the density**:

\[
\mathbf G[\mathbf P_n] = \mathbf G[\mathbf P_{n-1}] + \mathbf G[\mathbf P_n - \mathbf P_{n-1}] .
\]

Near convergence \(\Delta\mathbf P\) is tiny, so most blocks fail the
density-weighted test and are skipped. That holds however \(\mathbf P_n\)
was produced (DIIS, SOSCF, damping, level shift); only linearity is needed.
PySCF does the same (`get_veff` with `dm_last` / `vhf_last`).

Planck applies the test per shell-quartet block in the fused loop
(`screened` in `fused_fock.h`), with \(|D|\) taken as the shell-block maximum
over every density passed in. The SCF loops pass \(\Delta\mathbf P\)
(`direct_fock_rhf` / `direct_fock_uhf` in `scf.cpp`). In replication mode the
test is skipped: a representative block there is scattered onto symmetry
images whose density differs.

**The tolerance is the subtle part.** At \(\epsilon = \) `tol_eri`
(\(10^{-10}\)) the skipped set changes with \(\Delta\mathbf P\) every
iteration. The resulting error is no longer the same from one iteration to
the next, so DIIS cannot absorb it: the energy random-walks at the
\(10^{-8}\) level, and 12 waters in 6-31G\* need 24 iterations instead of 15.
A periodic full rebuild does not help (35 iterations with a rebuild every
5), because the problem is that the screening is inconsistent, not that
error accumulates. Running the density test at `tol_eri / 10` fixes it:

| test tolerance | Fock-build speedup | \(|\Delta E|\) vs full build | iterations |
|---|---|---|---|
| \(10^{-10}\) | 1.19–1.46× | up to \(1.5\times10^{-8}\) | 15 → 24 on 12 waters |
| \(10^{-11}\) (used) | 1.19–1.33× | \(\le 6\times10^{-10}\) | unchanged |
| \(10^{-12}\) | 1.12–1.21× | below print precision | unchanged |

(Water chains in 6-31G\*, cc-pVDZ and cc-pVTZ, four threads, at
`tol_density` \(10^{-7}\); the full record is in `docs/SCF_VS_PYSCF.md`,
step S3.) The lesson is general: **a screening error that is consistent
from iteration to iteration is harmless, but one that changes each iteration
is noise the convergence test will see.** The Schwarz table itself is never
density-screened.

Tightening \(\epsilon\) only moves the noise floor; it cannot remove it. At
the default `tol_density` (\(10^{-10}\)) even the \(10^{-11}\) test leaves the
DIIS error stalled at 1–3\(\times10^{-10}\), right at the convergence gate,
and 2 waters in cc-pVTZ took 88 iterations instead of 18. So `IncrementalFock`
(`src/scf/scf.cpp`) monitors both the physical commutator residual and
`delta_density_max`: once either falls below \(10^{-8}\) (`kOffBelow`), it
drops the density screen, tightens `tol_eri` to \(\min(\text{tol\_eri},
10^{-14})\), and rebuilds \(\mathbf G\) from the full \(\mathbf P\)
(`prepare_full_tight_rebuild`). It also resets \(\mathbf G\) periodically every
16 incremental steps (`kPeriodicRebuild`) and performs a final unscreened
verification rebuild at \(10^{-14}\) at convergence if the last build was
incremental or screened (`begin_final_verify`). The screen still pays over the
middle of the run; the tail is exact.

### Permutation Symmetry of the ERI Tensor

The ERI tensor has 8-fold permutation symmetry:

\[
(\mu\nu|\lambda\sigma) = (\nu\mu|\lambda\sigma) = (\mu\nu|\sigma\lambda)
= (\nu\mu|\sigma\lambda) = (\lambda\sigma|\mu\nu) = \cdots
\]

Practical stored-ERI implementations usually iterate only over canonical pair
quartets and scatter each computed value into all permutation-equivalent tensor
slots. In parallel codes those writes must still be race-free because different
canonical quartets can map onto the same physical tensor entry. If point-group
symmetry is also used, one computes only the canonical representative of each
symmetry orbit and writes the value back to the remaining orbit elements with
the appropriate phase factors.

### The Memory-Direct Fock Build

The scatter just described has an obvious flaw for direct SCF, where the only
consumer of the ERIs is the Fock matrix. The two-phase build computes a quartet,
scatters it into eight slots of an \(n_b^4\) array, and then, in a second
\(n_b^4\) sweep, contracts that array back down against the density into an
\(n_b^2\) matrix. The tensor is a write-only staging area: every value is stored
once and read once. For \(n_b = 200\) it is 12 GB of allocation to carry
information that never needed to be held.

The **memory-direct** (or *fused*) build eliminates it. As soon as a canonical
quartet's contracted value is known, it is accumulated directly into \(\mathbf
F\) along every element of its permutational orbit:

\[
G_{\mu\nu} \mathrel{+}= P_{\lambda\sigma}(\mu\nu|\lambda\sigma), \qquad
G_{\mu\lambda} \mathrel{-}= \tfrac{1}{2} P_{\nu\sigma}(\mu\nu|\lambda\sigma),
\qquad \dots
\]

applied for each of the (up to eight) distinct index tuples in the orbit.
Nothing larger than \(n_b^2\) is ever allocated, and the second \(n_b^4\) sweep
disappears entirely.

#### Why the per-component path has no degeneracy factors

This build is notoriously easy to get wrong, and the usual bug is in the
bookkeeping. When indices coincide — \(\mu = \nu\), or \(\lambda = \sigma\), or
\((\mu\nu) = (\lambda\sigma)\) — the eight-element orbit *collapses*: several of
the eight tuples name the same physical slot. The textbook fix is a table of
hand-derived degeneracy weights (\(\tfrac{1}{2}\), \(\tfrac{1}{4}\), …) covering
each collapse case, and getting one wrong produces an error that is small,
geometry-dependent, and miserable to find.

Planck sidesteps the whole issue. Instead of weighting, it **enumerates the
orbit's distinct tuples** and applies one unweighted contribution per distinct
tuple (`distinct_eri_orbit` in `src/integrals/fock_accumulate.h`).

Finding the distinct tuples needs no search. Take the eight in a fixed order:
\((ij|kl), (ji|kl), (ij|lk), (ji|lk)\) and then the same four with bra and
ket swapped. A tuple repeats an earlier one exactly when one of three
equalities holds. \((ji|\cdot)\) repeats \((ij|\cdot)\) iff \(i = j\);
\((\cdot|lk)\) repeats \((\cdot|kl)\) iff \(k = l\); and the swapped half
repeats the first half iff \(\{k,l\} = \{i,j\}\) as multisets. So the
distinct set is a fixed 8-bit keep-mask over the tuples. An earlier version
compared each tuple against every one already kept, and that pairwise search
was 17 % of a Fock build on its own, 3.7× the cost of the Fock writes it fed.
Replacing it with the mask gave 1.20× on a water chain, with the Fock matrix
byte-identical. The same tuples come out in the same order, so the
accumulation sequence is unchanged. Deduplication
then handles every collapse case automatically — and it reproduces the two-phase
result *by construction*, because a Phase-2 sweep over the tensor also reads
each distinct slot exactly once. There is no case analysis to get wrong.

This is correct only if the quartet loop visits each canonical \((\mu\nu|\lambda
\sigma)\) exactly once, which the canonical filter (\(\nu\ge\mu\), \(\sigma\ge
\lambda\), \((\lambda\sigma) \ge_{\text{lex}} (\mu\nu)\)) guarantees. The two
invariants are load-bearing together: dedup without the filter would
double-count, and the filter without dedup would miss the collapse cases.

Point-group symmetry composes on top without double-counting; see
"Symmetry inside the fused loop" below.

This is the path every explicit engine takes. The default (Auto) engine now
digests whole shell quartets at once, and there degeneracy weights come back,
at the level of shells rather than AOs, where they are three simple factors;
see "Digesting a whole block at once" below.

#### One loop, four engines

OS, HGP, Rys, and Rys-Auto had four copies of the identical two-phase builder.
They differ in exactly one expression — which per-quartet function returns the
contracted ERI — and all four of those have the same signature. So the engine
enters as a callable and the loop is written once, in
`src/integrals/fused_fock.h`. The engine-specific recurrences stay in their own
files; the traversal, screening, threading, and accumulation are shared.

That is still exactly true of the explicit engines. The default (Auto) engine
also hands the loop *block kernels*, which evaluate a whole shell quartet at
once ("Shell-level closed forms" and "The HGP block kernel" below). With
symmetric densities it then switches to a different traversal that digests
each block densely ("Digesting a whole block at once").

Screening happens at the block level: a Schwarz bound is computed per
shell-group pair and whole quartet blocks are rejected before any primitive work
is done.

The canonical filter can be hoisted to the block level the same way. A shell
group's components are contiguous in AO order, and the group pairs are
ordered by their first group. Suppose a ket block's first group \(C\) comes
before the bra's first group \(A\). Then every \(k\) in it is smaller than
every \(i\), so the block cannot hold a single canonical quartet
(\(k \ge i\) is required). The ket loop therefore starts at the first pair
whose first group is \(A\). That skips about half of the blocks surviving
Schwarz, and half of all component iterations. The blocks it skips never
contributed anything, so the result is byte-identical.

The loop also never builds a `ShellPair` of its own. Every caller already
passes the full per-AO pair list (`shell_pairs`, from `build_shellpairs`), so
the loop looks pairs up in an \(n_b \times n_b\) pointer table keyed on the AO
index. An earlier version rebuilt the pair — a heap allocation plus a `pow`
and an `exp` per primitive pair — for every surviving component quartet. That
rebuild was 8.4 % of a profile; removing it bought 1.16–1.26×, with the Fock
matrix byte-identical.

#### Dropping primitive pairs that cannot contribute

Every integral over a primitive pair carries the Gaussian product prefactor

\[
K_{ab} = \exp\!\Big(-\frac{\alpha\beta}{\alpha+\beta}\,R_{AB}^2\Big).
\]

For two primitives on the same atom, \(R_{AB} = 0\) and \(K_{ab} = 1\). For
two tight primitives on different atoms it collapses. Take \(\alpha = \beta =
10\) (a core-like exponent) 3 Å apart: \(\alpha\beta/(\alpha+\beta) = 5\),
\(R^2 \approx 32\) bohr², \(K \approx e^{-160}\). Contraction coefficients do
not rescue it. So in an extended system a large share of all primitive
pairs, and of the primitive quartets built from them, contribute nothing at
double precision. Their number also grows with the number of atom pairs.
Measured over the quartets the kernels actually execute: 19–37 % on water
clusters and naphthalene, against about 0 % on a single water.

The bound that makes dropping them safe comes from the \((ss|ss)\) form above.
Since \(0 \le F_0 \le 1\),

\[
\big|(ab|cd)_{\text{prim}}\big| \le |c_{ab} K_{ab}| \cdot |c_{cd} K_{cd}| \cdot
2\sqrt{\rho/\pi}\,\Big(\tfrac{\pi}{\zeta}\Big)^{3/2}\Big(\tfrac{\pi}{\eta}\Big)^{3/2}.
\]

Higher angular momentum multiplies this by geometric and exponent factors of
modest size: \(PA\), \(W-P\), \(1/2\zeta\), and in gradients \(2\alpha\). So a
pair whose \(|c_a c_b N_a N_b\,(\pi/\zeta)^{3/2} K_{ab}|\) is below
\(10^{-24}\), about \(e^{-55}\) for a unit pair, cannot move any integral by
more than \(\sim 10^{-19}\), far below one ulp of a Fock element. Planck drops
such pairs once, when the `ShellPair` is built. One place covers every engine,
the one-electron integrals and the gradients. The measured result is a Fock
matrix that is **byte-identical** on every probe fixture, with 18–19 % fewer
primitive quartets and a 1.04–1.15× faster build.

**Going further changes the answer, and that is a different decision.**
Skipping individual primitive quartets whose bound is below some
\(\varepsilon\) removes another ~20 % on water clusters. The Fock error then
grows like 300–500 × \(\varepsilon\), because many small omissions add up.
That is an approximation with a tolerance, like Schwarz screening itself,
not a free lunch. (Primitives that are not small but *redundant* are a
different matter: those are removed exactly, at basis-reading time — see
"Redundant Primitives and the Optimized General Contraction" in §4.) One trap is worth knowing in advance. The Schwarz table
\(Q(i,j) = \sqrt{(ij|ij)}\) is computed with the same integral kernel. If the
primitive skip is active while \(Q\) is built, \(Q\) comes out *smaller*
than the true \(\sqrt{(ij|ij)}\). Schwarz then stops being an upper bound, and
quartets that matter get screened out. In Planck's first experiment this
produced Fock errors of \(3\times10^{-6}\) at \(\varepsilon = 10^{-14}\), and
\(4.6\times10^{-10}\) even at \(\varepsilon = 10^{-20}\). The rule:
**an approximation must never enter a quantity that is used as a bound.**

#### Symmetry inside the fused loop

The ERI is computed once at each symmetry-orbit representative. When the
density is symmetric, that value is accumulated once, weighted by the orbit
size, and \(\mathbf G\) is symmetrized at the end (the skeleton scheme,
below); otherwise it is replicated across the orbit with the accumulated AO
sign, exactly as the tensor scatter does. Three things make finding the
representatives cheap.

**Recognize non-representatives without building the orbit.** The
representative is the lexicographically smallest canonical quartet in the
orbit. As soon as one operation maps a quartet, after canonicalization, to
something smaller, the quartet is not the representative. So the loop asks
that cheap question first (`is_orbit_representative`) and builds the full
orbit, into a reused buffer, only for representatives. Building every orbit
just to discard most of them used to be ~60 % of a symmetric build.

**Reject whole blocks.** A canonical quartet starts with its smallest AO.
Under a signed AO permutation, every component of a shell maps into one
shell on the image atom. So if an operation sends any of a block's four
shell groups to a group below the bra's first group \(A\), every component
quartet of the block has an image containing an AO smaller than its own
\(i\). None of them can be a representative, and the block is skipped with
one comparison per operation. Planck checks once per build that every
operation really does map groups onto groups, and turns the test off
otherwise. On \(D_{2h}\) naphthalene this skips 60 % of the blocks, but
gains only 1.07×: the rejected blocks were mostly cheap ones.

**Keep the symmetry code out of the non-symmetric loop.** The symmetry modes
(none, orbit replication, skeleton) are compiled as separate instantiations of
the loop body (`bra_body` in `src/integrals/fused_fock.h` takes
`std::integral_constant<int, 0/1/2>` plus a `batch_tag`; `dense_unit` takes
`std::true_type`/`std::false_type` for `skel_tag`). With the symmetry branches
inline, merely moving the orbit buffer slowed molecules *without* symmetry by
5 %, through code generation alone.

**How much eight operations can save.** The orbit–stabilizer theorem says
an orbit has \(|G|/|\mathrm{Stab}|\) members. Naphthalene is planar, and the
mirror plane containing the molecule maps every atom, and so every AO, to
plus or minus itself. That operation is in the stabilizer of every quartet,
so no orbit has more than \(8/2 = 4\) members: 13.37 M canonical quartets
reduce to 3.35 M representatives, a ratio of 3.99.

The plane's factor of 2 is not lost; it reappears as **integrals that must
vanish**. If an operation maps a quartet onto itself with sign \(-1\), the
integral equals its own negative, so it is zero. For the molecular plane
the sign is \((-1)^{n}\), with \(n\) the number of out-of-plane powers among
the four functions. So every quartet with an odd count vanishes, and Planck
skips it. 1.43 M of the 3.35 M representatives are skipped this way, so the
integral values actually computed fall 7.0× (13.37 M → 1.92 M), close to the
group order.

**Accumulating each representative once: the skeleton scheme.** If the
density is symmetric, \(O_R \mathbf P O_R^{\mathsf T} = \mathbf P\) for every
operation \(R\), then so is \(\mathbf G\). So each representative is
accumulated once, weighted by its orbit size \(|G|/|\mathrm{Stab}|\), into a
*skeleton* \(\mathbf G^{\text{skel}}\), and the build symmetrizes at the end:

\[
\mathbf G = \frac{1}{|G|}\sum_{R} O_R\, \mathbf G^{\text{skel}} O_R^{\mathsf T}.
\]

This is the Dupuis–King skeleton method. The symmetrization costs
\(n_b^2 |G|\), and it projects out the forbidden contributions on its own.
The condition is essential. For a density that is not symmetric (a PCM
reaction field, a symmetry-broken UHF solution), the true \(\mathbf G\) is
not symmetric either, and averaging over the group would destroy real
information. For those the fused loop *replicates* instead: it computes the
value at the representative and adds it at every member of the orbit, which
reproduces the integrals themselves and so works for any density. Planck's
full point-group HF path ("Planck's Full Point-Group ERI Reduction") uses the
skeleton scheme with dense operation matrices. The fused loop applies the
operations as signed permutations, so its symmetrization is a gather:

\[
G_{\mu\nu} = \frac{1}{|G|}\sum_R s_R(\mu)\,s_R(\nu)\,G^{\text{skel}}_{R(\mu)\,R(\nu)}.
\]

Three details make it work:

- **One pass over the operations per quartet.** Applying each operation once
  answers three questions together: is there a smaller image (then this is
  not the representative), how many operations fix the quartet (the
  stabilizer, which gives the orbit size), and does one fix it with sign
  \(-1\) (then it is forbidden). The orbit size is \(|G|/|\mathrm{Stab}|\)
  only because the operations form a group; Planck builds the identity plus
  every valid axis flip, which is closed under composition.
- **Check the density every call.** Each density the build contracts (P, or
  Pa and Pb) is tested against every operation, at a cost of
  \(n_b^2|G|\). Above a tolerance of \(10^{-10}\) the build replicates
  instead.
- **The forbidden test is only a saving.** Skipping a forbidden quartet saves
  its evaluation, but even if it were accumulated, the final symmetrization
  would cancel it exactly: the operation that fixes it with sign \(-1\) maps
  its contribution to its own negative. So no test on \(\mathbf G\) can tell
  whether the skip works. Inverting it is a mutation the gate cannot catch,
  and that is correct.

**What symmetry buys.** On naphthalene / 6-31G (\(D_{2h}\)), one Fock
build with the default (Auto) kernels, measured after the HGP block kernel
and before lanes and dense digestion (both builds have since got faster, the
symmetric one to 0.255 s):

| per Fock build | no symmetry | symmetry | ratio |
|---|---|---|---|
| canonical quartets visited | 13.37 M | 5.57 M | 2.4× |
| integral values computed | 13.37 M | 1.92 M | 7.0× |
| closed-form block calls | 1.87 M | 0.48 M | 3.9× |
| HGP block-kernel calls | 22.9 k | 6.9 k | 3.3× |
| accumulations into \(\mathbf G\) | 104.7 M | 15.0 M | 7.0× |
| build time | 1.00 s | 0.295 s | **3.4×** |

The values and the accumulations both fall by the full 7×. (Before the
skeleton scheme, replication rewrote every value across its orbit, and the
accumulations fell only 1.75×.) The build falls 3.4× because two kinds of
work shrink less:

- **Kernel calls are per block.** The kernels evaluate a whole shell quartet
  at once (the next two subsections), and a block is evaluated if any one of
  its components survives. Being forbidden depends on each component's axis
  labels, so almost no block vanishes entirely, and block calls fall only
  3.3–3.9×.
- **Every surviving canonical quartet still pays the orbit test.** Block
  rejection removes the blocks with no representative (5.57 M quartets
  visited rather than 13.37 M), but each quartet left must apply the
  operations, and each representative must apply all eight to count its
  stabilizer: 13 % of the symmetric build.

The ratio depends on how fast the rest of the build is. When the kernels
were per-component and slow, symmetry paid 4–5×; the block kernels sped up
the plain build, which evaluates 3–4× more blocks, more than the symmetric
one, and the ratio fell to 3.4× with both builds faster than before.

Who gains depends on where symmetric densities occur. Symmetric DFT does,
because SAO blocking keeps every iterate exactly symmetric. Direct HF on a
linear molecule does not: SAO blocking is not implemented for infinite point
groups, so the iterates of CO\(_2\) are not symmetric until convergence and
every build after the first replicates.

#### Shell-level closed forms for low angular momentum

All three engines share a calling convention: one call returns **one
Cartesian component** of a contracted quartet. That convention hides a cost
floor. Every call runs the full primitive loop — one Boys evaluation and one
prefactor product per primitive quartet — and the loop is repeated for every
component. An oxygen 1s in 6-31G\* has six primitives, so a single
\((1s\,1s|1s\,1s)\) is \(6^4 = 1296\) primitive quartets. A \((ps|ss)\) shell
quartet repeats that 3×, a \((pp|ss)\) 9×, a \((pp|pp)\) 81×.

How much of the cost is the recurrence, and how much is the primitive loop?
A closed-form \((ss|ss)\) kernel answers it directly. There is no recurrence
left in

\[
(ss|ss) = \sum_{pq} c_p c_q K_{AB} K_{CD}\, 2\sqrt{\rho/\pi}\; F_0(\rho R_{PQ}^2),
\]

yet written per component it was only **1.7×** faster than HGP. Written per
*shell quartet*, producing every component from one primitive pass, the same
idea measured **4.9×**. The lesson is that at low angular momentum the
recurrence is not the expensive part; repeating the primitive loop is.

**The raise chain.** For a shell quartet with total angular momentum
\(L = L_A + L_B + L_C + L_D \le 3\), treat the angular momentum as a short
list of *raises*, each a center (A, B, C or D) and an axis, applied in center
order. Per primitive quartet let \(\theta_m = c\,K_{AB}K_{CD}\,2\sqrt{\rho/\pi}
\,F_m(T)\). Let \(d\) be \(P-A\), \(P-B\), \(Q-C\) or \(Q-D\) for the raised
center, and let \(w\) be \(W-P\) for a bra raise or \(W-Q\) for a ket raise.
Then:

\[
\begin{aligned}
A_i(m) &= d_{1,i}\,\theta_m + w_{1,i}\,\theta_{m+1}\\
B_{ij}(m) &= d_{2,j}\,A_i(m) + w_{2,j}\,A_i(m{+}1) + [i{=}j]\,\kappa_{12}(\theta; m)\\
C_{ijk} &= d_{3,k}\,B_{ij}(0) + w_{3,k}\,B_{ij}(1)
 + [k{=}i]\,\kappa_{13}(A^{(2)}_j) + [k{=}j]\,\kappa_{23}(A_i)
\end{aligned}
\]

\(A^{(2)}_j\) is the second raise applied on its own. \(\kappa_{yx}\) is the
Obara–Saika coupling between a new raise \(x\) and the earlier raise \(y\)
that it lowers. Its form depends only on where the two raises sit:

| raises | \(\kappa_{yx}(X; m)\) |
|---|---|
| both on the bra | \(\bigl(X(m) - \tfrac{\rho}{\zeta}X(m{+}1)\bigr)/2\zeta\) |
| both on the ket | \(\bigl(X(m) - \tfrac{\rho}{\eta}X(m{+}1)\bigr)/2\eta\) |
| one on each side | \(X(m{+}1)/2(\zeta+\eta)\) |

These are exactly the VRR terms written out earlier in this section, unrolled
for a fixed small \(L\). Nothing here is new physics. What is new is the
**shape**: there are at most 27 outputs, every intermediate lives in
registers, and there is no scratch buffer, gather or HRR pass. (That is also
why this is not the "contract once per shell quartet" hoist, which measured
*slower*: the hoist kept the general VRR/HRR machinery and its buffers.)

**Feeding the kernel.** The kernel is given the pair of the *first* component
of each shell, because all components of a shell share the primitive data.
They do not all share the normalization, though. `coeff_product` carries the
first component's Cartesian norm, \(1/\sqrt{(2l_x-1)!!(2l_y-1)!!(2l_z-1)!!}\).
For a d shell that is \(1/\sqrt3\) on \(d_{xx}\) but 1 on \(d_{xy}\). So each
output is rescaled by its own ratio, which is exactly 1.0 for s and p. Leave
the ratio out and every off-diagonal d component is wrong by \(\sqrt3\). Only a
fixture with d shells can notice that.

**Reading the output.** The loop reads each component's slot from its
Cartesian exponents: walk the centers in order and emit one axis per unit of
\(x\), then \(y\), then \(z\). \(p_y\) on A followed by \(p_z\) on C is slot
\((1,2)\), and \(d_{xy}\) is \((0,1)\). Because the kernel applies raises in
the same order, one rule covers every layout. A per-layout switch would be a
place for bugs to hide.

**Engine purity.** The closed forms are one of the fused loop's *block
kernels* (next subsection), and only the Auto engine (the default) passes
any. An explicit `engine os`, `hgp` or `rys` gets the default
`NoBlockKernel` and stays exactly that engine. Otherwise the
cross-engine regression comparators would quietly compare the closed form
against itself. The closed forms are Coulomb-only. The range-separated
kernels scale \(T\), the prefactor, \(W-P\)/\(W-Q\) and the straddling
\(\kappa\) (the same `inv_2_delta` term behind the HGP screened-kernel bug), so
they stay on HGP until a screened sweep covers them.

**Verifying it.** Three checks, each aimed at a different way of being wrong.

- *Per quartet.* `planck-hgp-engine-smoke` runs every component quartet with
  \(L \le 3\) of water in 6-31G, 6-31G\* and cc-pVDZ through the kernel,
  feeding it exactly as the fused loop does, and compares against HGP. The
  worst relative difference is about \(6\times10^{-16}\).
- *Coverage.* The sweep also requires every reachable *layout* (the sorted
  tuple of raised centers) to occur. That requirement found a real fixture
  gap. A d on A with a p on B in the same pair needs the d's AO index first,
  and in water/6-31G\* nothing with p comes after oxygen's d. cc-pVDZ joined
  the gate because its hydrogen p shells do.
- *Mutation.* Each coupling term, the straddling \(\kappa\) and the norm
  ratio were deliberately broken in turn, and each break turned the gate red.
  A gate that has never failed proves nothing.

A fourth check guards the opt-in: a bitwise fingerprint of \(\mathbf G\)
built *with the flag off*. It caught a real bug. The first L ≤ 2 version
tested \(\sum L \le\) `max_l` without requiring `max_l` > 0, so
\((ss|ss)\) blocks (\(0 \le 0\)) took the closed form with the flag off. That
quietly changed every explicit engine, and the fingerprint moved on every
fixture.

**What it bought.** On 8 water / 6-31G, one thread, each step measured
against the build that already had the previous ones, so the factors
multiply:

| step | gain | build |
|---|---|---|
| reuse the caller's `ShellPair`s | 1.26× | 1.50 → 1.19 s |
| closed forms, \(L \le 1\) | ~1.25× | → ~1.0 s |
| one vector Boys call per primitive; single-pass accumulate | 1.16× | → ~0.82 s |
| closed forms, \(L = 2\) | 1.61× | → 0.52 s |
| closed forms, \(L = 3\) | 1.87× | → 0.28 s |
| closed-form orbit dedup (keep-mask) | 1.20× | → 0.23 s |
| skip blocks that cannot hold a canonical quartet | 1.06× | → 0.22 s |
| drop negligible primitive pairs (and whole-block symmetry rejection) | 1.14× | → 0.19 s |
| HGP block kernel for total \(L \ge 4\) (next subsection) | ~1.5× | → ~0.13 s |
| several primitive quartets per VRR pass (lanes) | 1.05× | → 0.129 s |
| digest each block densely (§ "Digesting a whole block at once") | 1.14× | → 0.113 s |
| one batched Boys call per block instead of one per primitive quartet | 1.05× | → 0.108 s |
| grow-only kernel scratch (no per-block `resize`) | ~1.00× | → 0.105 s |

That is about 14× overall. On d-containing 6-31G\* the closed forms alone
gave about 2.3×, because the classes they cover are a smaller share of its
build; the HGP block kernel (4.9× on its own) and the later steps took it to
about 18×. The grow-only scratch is worth 1.03–1.04× there and on cc-pVTZ,
where the HGP block kernel's buffers change size from block to block, and
nothing measurable on 8 water.
The gain always depends on how much of the build the covered classes account
for.

**What the profiling taught.**

- *A profile share is a lower bound* on what removing the work is worth. The
  `ShellPair` rebuild was 8.4 % of samples but worth 1.16–1.26×, because its
  allocator and cache traffic were charged to other frames.
- *Look for the cheap fix next to the hot frame.* The HGP seed made one Boys
  call per order through the loader's indirect call (6.8 % *self* time in the
  wrapper alone). One `boys_vec` call does the same work, bitwise-identically.
  OS had already made that change; HGP and the RI kernels never got it. The
  same idea one level up, one `boys_batch` call for all of a block's
  primitive quartets (core v1.2.0, now required), gave another 1.01–1.11×.
- *A share is not a promise.* Boys was 9–32 % of the build, and a 1.3–2.3×
  faster core plus batching realized only 1.03–1.13×: what remains is the
  core's evaluation itself. Scratch zeroing was 3.5 % of 8 water, and
  removing it bought nothing there.
- *Predict before measuring, and say where the prediction came from.* Every
  step was projected from the class shares beforehand. When a projection was
  wrong (one table row had misread the class data) the measurement exposed
  it, and that is the reason to write the projection down first.
- *Measure on a quiet comparison.* Apple-silicon timings are bimodal under
  load (P- and E-core scheduling). Compare best-of runs of interleaved
  binaries, or one binary with the feature switched off and on, never a
  single run.
- *A build in flight is not the source on disk.* Restoring a file within the
  same second a binary was linked made `make` skip a rebuild, and the next
  profile showed no change. Check `nm` or the fingerprint, not the timestamp.
- *Time the paths a change should not touch.* A change to the symmetry path
  slowed the non-symmetric path by 5 %, and only the A/B on a fixture without
  symmetry showed it.

Implementation: `src/integrals/low_l_eri.h` (kernel and axis readout
`ClosedFormBlockKernel::value`), `src/integrals/fused_fock.h` (block dispatch
and norm ratios), `tests/hgp_engine_smoke.cpp` (sweep),
`tests/eri_class_share_benchmark.cpp` (`planck-eri-class-share`: class shares,
fingerprints, `--profile`). The full record, including what is still open, is in
`docs/ERI_SHELL_QUARTET_FOCK_BUILD.md`.

#### The HGP block kernel: one primitive pass per shell quartet at any L

The closed forms stop at \(L = 3\). Above that every component still went
through per-component HGP, which reruns the whole primitive loop for every
Cartesian component: 27–78× per shell quartet wherever HGP runs. The fix is
the same idea at any \(L\): run the primitive loop once per shell quartet and
read every component out of it.

**The interface.** The fused loop talks to a *block kernel*:

```cpp
bool   prepare(const BlockEriRequest &r);        // false: this class is not mine
double value(ca, cb, cc, cd) const;              // component (ca cb | cc cd)
```

The request carries the first-component pairs, the four shells' component
views and \(L\) values, the per-AO norm ratio, and the kernel, \(\omega\) and a
primitive-screening threshold (the last two inert today, so later steps do
not change the signature). `prepare` runs lazily, at the first component that
survives the loop's filters, so a fully screened block costs nothing. When it
declines, the block falls back to the engine's per-component call. Kernels
chain (`AutoBlockKernel` in `src/integrals/auto_block_eri.h`): Auto uses the
closed forms for \(L \le 3\), then the 2D Rys block kernel for uncontracted /
lightly contracted high-\(L\) quartets (\(K = 1\) at \(L \ge 4\), \(K \le 3\)
at \(L \ge 7\)), and then the HGP block kernel for the remaining \(4 \le L \le 12\). Moving the closed forms behind this interface was
checked bitwise: twenty \(\mathbf G\) fingerprints, flag-off and at each
closed-form level on five fixtures, are unchanged.

**Index Cartesian functions by total \(L\), not by axis.** HGP already ran its
HRR once per shell quartet. What it did per component was size its VRR table
as a per-axis box \((l_x+1)(l_y+1)(l_z+1)\) for that component. An earlier
attempt to hoist the contraction to the shell quartet kept that layout and
made the box the per-axis *maximum*, a cube. For \((dd|dd)\) that is
\(5^3 = 125\) cells per side and \(M = 24\) Boys orders, against 35 Cartesian
functions with \(|e| \le 4\) and \(M = 8\). It also snapshot-copied the
accumulator and re-gathered a sub-box for every component. It measured
1.14–1.62× *slower* than per-component HGP. The block kernel instead
numbers the functions L-major,

\[
\text{index}(x,y,z) = \binom{L+2}{3} + \tfrac12 (L-x)(L-x+1) + z,\qquad L = x+y+z,
\]

with a precomputed table giving, for each function, its components, the
index of \(e - 1_i\) and \(e + 1_i\) on each axis, and its build axis.

**The three phases.**

1. **VRR, once per primitive quartet**, building \([e0|f0]^{(m)}\) for
   \(|e| \le L_A+L_B\), \(|f| \le L_C+L_D\), in the Obara–Saika W form:
   \[
   \begin{aligned}
   [e{+}1_i|0]^{(m)} &= PA_i\,[e]^{(m)} + WP_i\,[e]^{(m+1)}
     + \tfrac{e_i}{2\zeta}\bigl([e{-}1_i]^{(m)} - \tfrac{\rho}{\zeta}[e{-}1_i]^{(m+1)}\bigr)\\
   [e|f{+}1_j]^{(m)} &= QC_j\,[e|f]^{(m)} + WQ_j\,[e|f]^{(m+1)}
     + \tfrac{f_j}{2\eta}\bigl([e|f{-}1_j]^{(m)} - \tfrac{\rho}{\eta}[e|f{-}1_j]^{(m+1)}\bigr)
     + \tfrac{e_j}{2(\zeta+\eta)}[e{-}1_j|f]^{(m+1)}
   \end{aligned}
   \]
   Each function is built along its first nonzero axis, so its
   predecessors are always earlier in the L-major order.
2. **Contract** the \(m = 0\) slice over primitive quartets, only for
   \(|e| \ge L_A\) and \(|f| \ge L_C\), the cells HRR reads.
3. **HRR, once per shell quartet**:
   \((a,b{+}1_i| = (a{+}1_i,b| + (A-B)_i(a,b|\) on the bra for every
   ket function, then the same on the ket for each final \((a,b)\).
   Components are read out by their L-major index and scaled by their norm
   ratio, exactly as the closed forms are.

**Verifying it.** `planck-hgp-engine-smoke` sweeps every shell quartet of
water in 6-31G, 6-31G\*, cc-pVDZ and cc-pVTZ through the kernel, fed as the
fused loop feeds it, and compares every component against per-component
HGP: 4.6 million component quartets in 256 classes up to \((ff|ff)\), worst
relative difference \(8.9\times10^{-15}\), in a few seconds. Six mutations
were each caught: dropping any of the three VRR coupling terms, flipping
either HRR sign, dropping the norm ratio. The HRR and norm mutations fail
only one fixture each: an HRR with \(A \ne B\) and \(L_B > 0\) first appears
in cc-pVDZ, whose hydrogen p shells follow the oxygen shells, and the norm
ratio matters only for d and higher. A sweep on 6-31G alone would have missed
both.

**Dispatch by measurement.** The probe (`planck-eri-class-share`) builds
\(\mathbf G\) with the block kernel on one total-\(L\) class at a time,
on top of the closed forms, against the closed forms alone. Every class from
\(L = 4\) to \(12\) won or tied, so Auto uses it for all of them:

| fixture | closed forms only | + HGP block kernel | speedup |
|---|---|---|---|
| 8 H2O / 6-31G | 0.204 s | 0.137 s | 1.5× |
| 4 H2O / 6-31G\* | 0.509 s | 0.104 s | 4.9× |
| 4 H2O / cc-pVDZ | 2.658 s | 0.572 s | 4.7× |
| 1 H2O / cc-pVTZ | 1.660 s | 0.128 s | 13× |

The gain grows with angular momentum, because the per-component path
repeated its primitive loop once per component, and the number of components
grows as \(L^2\) per shell.

**Several primitive quartets per pass (lanes).** Profiling the block kernel
then showed where its time goes: the ket VRR, at about 3 GFLOP/s. A primitive
quartet writes only 180–300 table elements into a 5–7.5 KB table, so the cost
is the fixed overhead of a small recurrence per primitive quartet, not the
arithmetic and not memory. Two attempts to cut the arithmetic confirmed it.
The electron-transfer recurrence did less work but bought only 1.04–1.06× at
equal precision, and a unit-stride row layout was time-neutral. What helps is
running several primitive quartets through one pass. `hgp_block::vrr_lanes<B>`
evaluates the VRR for B primitive quartets at once, with the lane index
innermost (`[e][f][m][lane]`) so every innermost loop has compile-time length
B. Blocks with at least three primitive quartets use B = 4, padding the last
group with zero-weight lanes; smaller blocks run the same code with B = 1,
so the recurrence is written once. B = 2 sits
between, B = 8 is slower than 4, and a three-quartet block is cheaper padded
to four than run one at a time. One thread, against the scalar kernel:

| fixture | scalar | lanes | speedup |
|---|---|---|---|
| 1 H2O / cc-pVTZ | 0.127 s | 0.092 s | 1.38× |
| 4 H2O / 6-31G\* | 0.100 s | 0.081 s | 1.23× |
| 4 H2O / cc-pVDZ | 0.548 s | 0.453 s | 1.21× |
| 8 H2O / 6-31G | 0.136 s | 0.129 s | 1.05× |

The gate is the same block sweep (worst \(1.1\times10^{-14}\)), and three
mutations aimed at the lanes each fail it: dropping the laned \(W-Q\) term,
giving padding lanes a nonzero weight, contracting lane 0 only.

**What it taught.** The idea that failed (contract once per shell quartet)
and the idea that worked are the same idea. The failure was in the data
layout: an axis-indexed cube carries cells no component reaches and Boys
orders no recurrence reads, and the per-component gathers cost more than the
saved primitive loop. Before abandoning an idea that measured slower, check
whether the measurement was of the idea or of its first implementation.

**Where it is still slow: one primitive, high L.** Lanes need several
primitive quartets, and cc-pVTZ's polarization shells have one. On those
blocks (K = 1, \(L \ge 4\)) the HGP block kernel is 4–5.5× libcint, and
its VRR *alone* costs more than libcint's whole quartet. The table
\([e0|f0]^{(m)}\) over every \(e, f, m\) is simply more work than a Rys code
does when there is no contraction to amortize it over. A 2D Rys block
kernel (§11, "The 2D Rys Block Kernel") is twice as fast on exactly those
blocks and slower everywhere else.

Implementation: `src/integrals/block_eri.h` (interface, `NoBlockKernel`,
`ChainBlockKernel`), `src/integrals/hgp_block_eri.h` (kernel),
`src/integrals/auto_block_eri.h` (`auto_block_kernel`), `tests/hgp_engine_smoke.cpp`
(sweep), `tests/eri_class_share_benchmark.cpp` (per-class timing).

#### Digesting a whole block at once

Once the kernels produce a whole shell quartet per call, the rest of the loop
still treats integrals one at a time. Each component is read out of the
block, run through the canonical filter, the component Schwarz test and the
orbit dedup, and written into \(\mathbf G\) at up to eight places on its own.
A census measured what that costs: digesting each block densely instead
would make the whole build 1.11–1.26× faster at unchanged precision, because
the per-component digestion took 1.8–2.6× the time of the dense one. It also
explained why an earlier plan to batch same-class blocks across a bra pair
had nothing to buy: as long as every value leaves its kernel and is digested
alone, the cost outside the kernels does not move.

**Visit each unordered block pair once.** The dense loop visits each pair of
shell pairs \(p \le q\) once and reads every component of the block, including
the non-canonical ones that the per-component filter would discard. That
changes the bookkeeping. Within a block \((AB|CD)\) every component
\((ab|cd)\) is a distinct member of its permutational orbit, except that a
diagonal shell pair (\(A = B\)) produces both \((ab|\cdot)\) and
\((ba|\cdot)\), and \(p = q\) produces both \((ab|cd)\) and \((cd|ab)\). So
the weights the per-component path avoided come back, but at shell level,
where they are just three factors:

\[
\text{deg} = (A{=}B\;?\;1:2)\,(C{=}D\;?\;1:2)\,(p{=}q\;?\;1:2).
\]

With \(v' = \text{deg}\cdot(ab|cd)\), six writes per component and one
symmetrization at the end reproduce the full eight-fold sum:

\[
\begin{aligned}
G_{ab} &\mathrel{+}= \tfrac12 P_{cd}\,v', & G_{cd} &\mathrel{+}= \tfrac12 P_{ab}\,v',\\
G_{ac},\ G_{bd},\ G_{ad},\ G_{bc} &\mathrel{-}= \tfrac18 P_{bd}v',\ \tfrac18 P_{ac}v',\ \tfrac18 P_{bc}v',\ \tfrac18 P_{ad}v',
\end{aligned}
\qquad \mathbf G \leftarrow \tfrac12(\mathbf G + \mathbf G^{\mathsf T}).
\]

The other modes use the same writes with their own coefficients: raw
exchange is \(+\tfrac14\), and unrestricted exchange is \(-\tfrac14\) per spin
density. These weights were derived once and are pinned by a gate that
breaks each of them on purpose.

**Why it needs a symmetric density.** The final symmetrization is what lets
six writes stand in for eight, and it keeps only the part of \(\mathbf G\)
that is symmetric. For a symmetric \(\mathbf P\) that is all of it. For a
non-symmetric \(\mathbf P = \mathbf S + \mathbf A\), exchange built from the
antisymmetric part \(\mathbf A\) is itself antisymmetric, and averaging with
the transpose deletes it. SCF densities are symmetric, but the J and K entry
points also serve response code, which can pass anything. So the dense path
is chosen **once per build**, and only when every density is symmetric to
\(10^{-10}\). Anything else takes the per-component loop and is reproduced
bit for bit.

The choice cannot be made per block. The dense loop visits \(p \le q\), while
the per-component canonical filter works on AO indices and needs some kets
with \(q < p\). Mixing the two inside one build would count some integrals
twice and drop others. So the build is all-dense or all-per-component, and
dense requires that the block kernels accept every block. Each kernel says
so itself through `covers(total_L, kernel)`, and the build asks for every
total \(L\) up to four times its largest shell \(L\). Today that means Auto,
the Coulomb kernel, and shells up to f (total \(L \le 12\)). Explicit engines keep the
per-component loop, so the cross-engine comparators still compare engines.

**Screening stays exactly the same.** The dense loop still skips a component
whose Schwarz product is below the tolerance. Without that mask the new
\(\mathbf G\) differs from the old by about \(10^{-10}\), the size of what
the tolerance drops; with it, by at most \(10^{-13}\), which is summation
order. The mask costs about 3 %.

**Specialize the inner loop.** The first version looped over two output
channels with a check per component for which writes were active, so that
one body served every mode. It gave 1.09–1.18× against the census's
1.11–1.26×. Compiling one inner loop per active combination of writes
(Coulomb and exchange, into either output) recovered almost all of the gap:

| fixture | today | dense | 1 thread | 4 threads |
|---|---|---|---|---|
| 8 H2O / 6-31G | 0.129 s | 0.113 s | 1.14× | 1.12× |
| 4 H2O / 6-31G\* | 0.082 s | 0.070 s | 1.17× | 1.17× |
| 4 H2O / cc-pVDZ | 0.453 s | 0.410 s | 1.11× | 1.11× |
| 1 H2O / cc-pVTZ | 0.092 s | 0.076 s | 1.22× | 1.09× |

The four-thread drop on cc-pVTZ is load imbalance. Visiting \(p \le q\) gives
the early bra pairs more kets than the late ones, and contiguous chunks hand
the first thread most of the triangle. The schedule fixed it, not the
families once expected to (§ "Threading").

**With point-group symmetry.** In the skeleton scheme (§ "Symmetry inside the
fused loop") each component of a dense block carries the skeleton weight of
its canonical form: the orbit size if it is its orbit's representative and
not forbidden, and 0 otherwise. Because classes and weights compose, the
final symmetrizations then do the rest: first \(\tfrac12(\mathbf G + \mathbf
G^{\mathsf T})\), then the average over the group. Replication mode, used for
non-symmetric densities, keeps the per-component loop.

The weight test can mostly be decided per block. Shells are contiguous in AO
order, so an operation that sends the block's four shells to a *different*
canonical shell quartet decides every component the same way. If the image
sorts lower, no component of the block can be a representative, and the
block is skipped. If it sorts higher, that operation can never reject a
component of the block. Only operations that map the block's shell quartet
onto itself are applied component by component, and an operation that
fixes every AO (the identity, or the mirror through a planar molecule) needs
only a sign test, never canonicalization.

The per-block test itself has to be cheap, because it runs for every
operation on every block pair, about 1.9 M × 8 on naphthalene. Canonicalizing
the four shell indices each time cost more than the per-component test did.
Instead, each operation's image of each shell pair is tabulated once per
build. Shell pairs are numbered in lexicographic order, so the image of a
block is just the sorted pair of two table entries, and "sorts lower" is two
integer comparisons. On naphthalene / 6-31G (\(D_{2h}\)) the symmetric
build goes from 0.273 to 0.206 s (1.32×) at one thread, and 1.33× at four.

The first attempt at this optimized the wrong call site. The profile named
the canonicalization function, and only the per-component calls were removed
at first. Time improved by 3 %, but the function's profile share did not
move. That unchanged share, not the small time gain, was the sign that the
hot calls were elsewhere.

**Verifying it.** `planck-fock-accumulate` builds \(\mathbf G\) twice with
the production kernels, dense on and off, for every term mode, restricted and
unrestricted, on water in four bases, at two Schwarz tolerances, and under
water's \(C_{2v}\) group. The worst difference is \(8.9\times10^{-14}\)
without symmetry. A counting kernel asserts that the dense build prepared
exactly the expected blocks, so the gate cannot pass on the old path. Nine
mutations, each caught, cover every degeneracy factor, the exchange
coefficient, the symmetrization, the Schwarz mask, the skeleton weight, the
block rejection and the stabilizer count.

Two traps came up while building that gate:

- **A copied `Calculator` hides the point group.** `update_integral_symmetry`
  matches basis functions to shells by pointer, and a copy's basis functions
  still point at the original's shells. On the copy only the identity
  operation survived, so the first "\(C_{2v}\)" gate tested a one-element
  group and passed.
- **zsh does not split an unquoted variable into words.** A benchmark loop
  `for f in "8 6-31g" ...; ./bench --k1 $f` passed one argument, missed the
  mode and ran the full default sweep, minutes per fixture with no matching
  output. Use `${=f}`.

Implementation: `src/integrals/fused_fock.h` (`dense_digest`, the build-level
predicate, `dense_body`), `tests/fock_accumulate.cpp` (`check_dense_digest`),
`tests/eri_class_share_benchmark.cpp` (`--k1`).

#### Threading: the schedule and the partition of work

**A triangle needs a cyclic schedule.** Bra pair \(p\) visits every ket
\(q \ge p\), so the work per bra falls linearly. Contiguous chunks
(`schedule(static)`) handed the first of four threads
\(1 - (3/4)^2 = 44\,\%\) of it, a 2.29× ceiling, and that is what four
threads measured. Dealing the bras out round-robin, one at a time, spreads
the long and short rows evenly: 1.10–1.97× at four threads for one changed
line, and 3.4–3.7× scaling from one thread.

**The reduction must be in a fixed order.** The accumulations into
\(\mathbf F\) are **read-modify-write**, unlike the store-only scatter of
the tensor build. A store-only scatter is order-independent: every writer
stores the same value, so the result is bitwise-identical no matter how
threads interleave. A summation is not: floating-point addition is not
associative, so summing partials in completion order makes the result drift.
Never `omp atomic`, never `omp critical`. That is exactly the bug that
produced the historical \(\sim10^{-10}\) jitter in the DFT XC grid
reduction.

**A fixed summation order is necessary but not sufficient.** The first
version gave each *thread* its own \(\mathbf G\) partial and summed them in
thread-index order. That is reproducible at a given thread count, but the set
of bras each thread owns, and so the set of terms in each partial, depends on
how many threads there are. Change `OMP_NUM_THREADS` and the partials round
differently. Measured on CO\(_2\)/6-31G\* direct: all ten printed Hartree
digits agreed between 1 and 4 threads, but the DIIS residuals and the last
digit of the kcal/mol energy did not.

What must be fixed is the **partition of work into accumulators**, not just
the order they are summed. The loop now keys each partial on a *bin*, a fixed
function of the bra index (bra \(\bmod\) \(n_\text{bins}\)); each bin
holds its bras in increasing order, and the merge sums the bins element by
element in bin order. \(n_\text{bins}\) depends on \(n_b\) alone (64,
fewer once \(64\,n_b^2\) doubles pass 256 MB per output, at least 8), never
on the thread count. Now \(\mathbf G\) is bitwise identical at 1, 2, 4 and
8 threads. This is the same rule the FCI sigma build and FCIQMC follow.

**Determinism then frees the schedule.** Once a bin's result does not depend
on which thread computes it, the bins can be handed out dynamically
(`schedule(dynamic, 1)` over bins) without losing anything. That mattered
under symmetry: the skeleton scheme skips work unevenly, and with a static
deal three of four threads waited 10–17 % at the loop's closing barrier on
naphthalene. Dynamic bins gave 1.06× there at four threads. The bin count is
a trade: 16 or 32 bins balance worse, and 128 bins cost 1.4–2.2 % at one
thread in zeroing and merging partials.

The gate is `check_thread_count_invariance` in `planck-fock-accumulate`: the
per-component path and the dense path (restricted and unrestricted) must give
the same bits at every thread count. Tying the bin count to the thread count,
the old behaviour in another form, fails all three.

#### MPI distribution

Because the loop already accumulates into a small matrix, distributing it is
almost free. Ranks stripe over the bra shell-pair index, each computing a
disjoint subset of quartets into its own local \(\mathbf G\), and a single
`Allreduce` at the end sums the \(n_b^2\) matrices. The communication volume is
\(O(n_b^2)\) per SCF iteration — not \(O(n_b^4)\), which is the whole point: no
integrals cross the wire, only the Fock matrix does.

The MPI surface is confined to `src/base/mpi_env.h`, which compiles to rank 0 /
size 1 / no-op reductions in the serial binaries. So the stride degrades to the
full loop, the reduce touches nothing, and the serial and MPI builds are
bitwise-identical — verified by `water_rhf_mpi_smoke` and `water_dft_mpi_smoke`.
Three further cases run Auto direct SCF, which takes the dense digestion
above, against serial: RHF on four waters in cc-pVDZ and UHF H₂O⁺ in
6-31G\* are identical at 2 and 4 ranks, and B3LYP water in 6-31G\* differs
by \(1.4\times10^{-14}\) Eh (`*_auto_direct_mpi_smoke`).

Implementation: `src/integrals/fused_fock.h` (loop),
`src/integrals/fock_accumulate.h` (orbit accumulation),
`src/integrals/quartet_orbit.h` (symmetry-orbit dedup), `src/base/mpi_env.h`.

---

## 10. Spherical Harmonic Basis Functions

The integral engine of the previous section is built entirely on *Cartesian*
Gaussians — products of monomials \(x^{l_x}y^{l_y}z^{l_z}\) times a Gaussian
radial factor. But most modern basis sets (the correlation-consistent
`cc-pVNZ` family, the Karlsruhe `def2` sets, and others) are *defined* in terms
of real spherical harmonics. This section explains why the two differ, how one
is obtained from the other by a fixed linear transform, exactly how that
transform threads through every integral, and what is gained by working in the
spherical basis.

### Why Cartesian and Spherical Differ

For a shell of angular momentum \(L\) there are

\[
n_{\text{cart}} = \frac{(L+1)(L+2)}{2}
\qquad\text{Cartesian functions, but only}\qquad
n_{\text{sph}} = 2L+1
\]

genuine angular degrees of freedom. The two counts agree for \(L=0\) (1 = 1)
and \(L=1\) (3 = 3), but diverge from \(L=2\) onward: 6 Cartesian d-functions
versus 5 spherical, 10 versus 7 f-functions, 15 versus 9 g-functions, and so on.

The discrepancy is not redundancy in the loose sense — the extra Cartesian
functions are linearly independent — it is *contamination by lower angular
momentum*. Consider the six Cartesian d-functions
\(\{x^2, y^2, z^2, xy, xz, yz\}\). Their symmetric combination

\[
x^2 + y^2 + z^2 = r^2
\]

is spherically symmetric: it is an \(s\)-type ( \(L=0\) ) function dressed in a
degree-2 polynomial. It carries no \(d\) angular character at all. The Cartesian
d-shell therefore spans the five true \(d\) spherical harmonics **plus** one
spurious \(s\)-like function. In general the \(n_{\text{cart}}\) Cartesian
functions of degree \(L\) decompose as

\[
n_{\text{cart}} \;=\; \underbrace{(2L+1)}_{\text{pure }L}
\;+\; \underbrace{(2(L-2)+1)}_{\text{contaminating }L-2}
\;+\; \underbrace{(2(L-4)+1)}_{\text{contaminating }L-4} \;+\; \cdots
\]

so a Cartesian g-shell (15 functions) is \(9 = 2\cdot4{+}1\) true g-functions,
plus \(5\) d-like and \(1\) s-like contaminants hidden inside degree-4
polynomials (\(r^2\) times a d, \(r^4\) times an s). The spherical basis keeps
only the pure-\(L\) part and discards the contamination.

### Why Spherical Usually Gives a Higher Energy

A direct consequence of the counting above: for any shell with \(L \ge 2\), the
Cartesian basis spans the spherical basis **plus** the contaminating lower-\(L\)
functions. The spherical variational space is therefore a strict *subspace* of
the Cartesian one (same primitives, fewer angular combinations).

Hartree-Fock is variational — it returns the lowest energy reachable inside the
span of the basis. Minimizing over a larger space can only do as well or better,
so

\[
E_{\text{cart}} \;\le\; E_{\text{sph}} .
\]

The spherical energy is (weakly) *higher* not because spherical is "worse" but
because the extra Cartesian functions are additional variational freedom: the
\(r^2\)-type contaminants act as extra, redundant \(s\)/\(d\) character on the
atom and lower the energy slightly by filling in space the pure harmonics omit.
The gap is purely the energy these spurious functions buy; it vanishes for an
s/p-only basis (where the two bases coincide) and grows with the angular
momentum present. Crucially this lower Cartesian number is **not** more accurate
— it is the energy of a *different, larger* basis than the one the set was
parameterized for, which is exactly why standard references (and Planck, in
`basis_type spherical`) report the spherical value. See *Why Use Spherical
Harmonics at All* below.

### The Real Solid Harmonics

The pure angular functions are the **real solid harmonics** \(S_{L,m}(\mathbf r)\),
\(m = -L, \dots, +L\). They are the unique (up to sign and scale) degree-\(L\)
homogeneous polynomials that are *harmonic*, i.e. annihilated by the Laplacian:

\[
\nabla^2 S_{L,m} = 0 .
\]

This single property is what removes the contamination: \(r^2\) is **not**
harmonic (\(\nabla^2 r^2 = 6 \neq 0\)), so any \(r^2\)-bearing component is
automatically excluded. For \(L=2\) the five real solid harmonics are the
familiar shapes

\[
d_{xy},\; d_{yz},\; d_{z^2}\!\propto 2z^2-x^2-y^2,\; d_{xz},\; d_{x^2-y^2}\!\propto x^2-y^2 ,
\]

each a Laplacian-free combination of the Cartesian monomials. Because each
\(S_{L,m}\) is a fixed linear combination of the degree-\(L\) Cartesian
monomials, the relationship between the two bases is a constant matrix that
depends only on \(L\) — not on the molecule, the exponents, or the geometry.

### The Transform Matrix

For one shell, collect the \(n_{\text{cart}}\) Cartesian functions into a vector
\(\boldsymbol\chi^{\text{cart}}\) and the \(n_{\text{sph}}\) spherical functions
into \(\boldsymbol\chi^{\text{sph}}\). There is a fixed rectangular matrix
\(\mathbf c\) of shape \(n_{\text{sph}} \times n_{\text{cart}}\) with

\[
\chi^{\text{sph}}_{m} \;=\; \sum_{k=1}^{n_{\text{cart}}} c_{mk}\,\chi^{\text{cart}}_{k} .
\]

Each row of \(\mathbf c\) holds the coefficients of one real solid harmonic in
the Cartesian monomials. The matrix is *not square*: it has more columns than
rows. Its kernel (the directions sent to zero) is exactly the contamination
subspace — the \(r^2\)-, \(r^4\)-, … bearing combinations. This is the key
structural fact that everything below depends on:

Because the Cartesian functions within a shell are not mutually orthogonal
(\(\mathbf S^{\text{cart}} \neq \mathbf I\); see the next subsection), the
rows of \(\mathbf c\) are normalized in the Cartesian overlap metric rather
than the Euclidean metric:
\[
\bigl(\mathbf c\,\mathbf S^{\text{cart}}_{\text{shell}}\,\mathbf c^{\mathsf T}\bigr)_{mm} = 1,
\qquad
\mathbf c\,\mathbf c^{\mathsf T} \neq \mathbf 1_{n_{\text{sph}}}.
\]
Equivalently, \(\mathbf c^{\mathsf T}\mathbf c\) is not a Euclidean orthogonal
projector, and \(\mathbf c\) is not invertible because its \(2L+1\) rows span
only the harmonic subspace and annihilate the Cartesian contamination.

For a whole molecule the per-shell blocks are assembled into one
block-diagonal matrix \(\mathbf C\) of shape
\(N_{\text{sph}} \times N_{\text{cart}}\), where
\(N_{\text{sph}} = \sum_{\text{shells}} (2L+1)\) and
\(N_{\text{cart}} = \sum_{\text{shells}} (L+1)(L+2)/2\). Block \(s\) on the
diagonal is the \(\mathbf c\) for that shell; everything off the shell's own
block is zero, because solid harmonics mix only the Cartesian functions of the
*same* shell.

### A Normalization Subtlety

One detail trips up naïve implementations. The Cartesian functions *within a
shell are not mutually orthogonal*: for example the overlap
\(\langle x^2 \mid y^2 \rangle\) of two normalized Cartesian d-functions is
\(1/3\), not 0. Consequently the rows of the bare solid-harmonic matrix
\(\mathbf c\), although correct in *direction*, do not automatically yield
unit-normalized spherical functions when expressed over the (already
individually normalized) Cartesian functions. Worse, for contracted shells the
required rescaling depends on the contraction, so it cannot be written down from
\(L\) alone.

The fix is to fix the scale *after the fact* using the real overlap matrix. Let
\(\mathbf S^{\text{cart}}\) be the Cartesian overlap. The spherical overlap is
\(\mathbf S^{\text{sph}} = \mathbf C\,\mathbf S^{\text{cart}}\,\mathbf C^{\dagger}\),
and we rescale each row \(m\) of \(\mathbf C\) by
\(1/\sqrt{(\mathbf C\,\mathbf S^{\text{cart}}\,\mathbf C^{\dagger})_{mm}}\) so
that the diagonal of \(\mathbf S^{\text{sph}}\) is exactly 1. After this single
calibration the spherical functions are properly normalized and the *same*
calibrated \(\mathbf C\) is reused for every other quantity. A quick correctness
check on any implementation: the diagonal of the spherical overlap must be all
ones.

### How the Integrals Transform

The decisive practical point is that **the integral engine never has to change**.
All one- and two-electron integrals are evaluated in the Cartesian basis exactly
as in the previous section, and the spherical results are obtained by contracting
the Cartesian results with \(\mathbf C\). Because integration is linear and
\(\mathbf C\) is a constant matrix, the transform commutes through every
integral.

**One-electron matrices** (overlap \(\mathbf S\), kinetic, nuclear attraction,
the core Hamiltonian \(\mathbf H\), dipole and higher multipole matrices) are
rank-2 objects with one Cartesian index on each side. Each transforms by a
two-sided product:

\[
\mathbf M^{\text{sph}} \;=\; \mathbf C\,\mathbf M^{\text{cart}}\,\mathbf C^{\dagger},
\qquad
M^{\text{sph}}_{pq} = \sum_{\mu\nu} C_{p\mu}\,M^{\text{cart}}_{\mu\nu}\,C_{q\nu} .
\]

The \(N_{\text{cart}} \times N_{\text{cart}}\) Cartesian matrix becomes an
\(N_{\text{sph}} \times N_{\text{sph}}\) spherical one — smaller, with the
contaminated rows and columns projected out.

**The two-electron integrals** \((\mu\nu\,|\,\lambda\sigma)\) form a rank-4
tensor, so the transform contracts **all four indices**, once each:

\[
(pq\,|\,rs)^{\text{sph}}
= \sum_{\mu\nu\lambda\sigma}
  C_{p\mu}\,C_{q\nu}\,C_{r\lambda}\,C_{s\sigma}\,
  (\mu\nu\,|\,\lambda\sigma)^{\text{cart}} .
\]

Carrying this out as one giant sum would scale as \(N^8\); instead it is done as
four successive single-index contractions (`transform_eri_cart_to_sph` in
`src/basis/spherical.cpp`, used on the symmetry-reduced ERI paths), or even
better, transformed **per shell quartet on the fly** (`RysQuad::_compute_2e_spherical`
in `src/integrals/base.h` / `rys.cpp`, the default non-symmetric conventional
spherical path) so that the full \(N_{\text{cart}}^4\) Cartesian tensor is never
materialized. The result is the spherical ERI tensor, dimension
\(N_{\text{sph}}^4\) rather than \(N_{\text{cart}}^4\).

**Energies and densities** then live entirely in the spherical basis: the SCF
builds its Fock matrix, density, and orbitals at dimension \(N_{\text{sph}}\).
Note that running SCF in the Cartesian basis and discarding the contamination
afterward does **not** reproduce the spherical SCF energy: in a molecule or
multi-shell atom, the \(r^2\) \(s\)-type contaminant of a Cartesian \(d\)-shell
couples to \(s\)-shells and functions on other atoms through \(\mathbf S\),
\(\mathbf H_{\text{core}}\), and the ERIs, which is why \(E_{\text{cart}} < E_{\text{sph}}\).

**An aside on covariant vs. contravariant objects.** The two transformation
patterns above — \(\mathbf C\) on one side and \(\mathbf C^{\dagger}\) on the
other for matrices, four \(\mathbf C\)s contracting all four indices for the
ERI tensor — are not chosen by convention. They are forced by what kind of
geometric object each quantity is under the Cartesian → spherical change of
basis \(\chi^{\text{sph}}_p = \sum_\mu C_{p\mu}\,\chi^{\text{cart}}_\mu\):

- **Contravariant indices** are those that follow the basis. The expansion
  coefficients of a vector in the basis (e.g. MO coefficients
  \(C^{\text{MO}}_\mu\) in the AO basis, or density-matrix indices) transform
  the *opposite* way the basis functions do, picking up factors of
  \(\mathbf C^{\dagger}\) when going Cartesian → spherical. In index
  notation we write them with the index *up*: \(P^{\mu\nu}\).
- **Covariant indices** are those that act *on* the basis. Matrix elements
  of an operator,
  \(M_{\mu\nu} = \langle \chi_\mu | \hat O | \chi_\nu \rangle\), inherit one
  factor of the basis-function transform on each side, so they pick up
  \(\mathbf C\) on each Cartesian index when going to the spherical basis.
  Index *down*: \(M_{\mu\nu}\). Bra/ket angle-bracket notation already
  encodes this distinction — the bra side is covariant, the ket side
  contravariant.
- **Scalars** like total energies and traces have no free indices and are
  basis-invariant by construction; one can check that
  \(\operatorname{tr}(\mathbf P^{\text{sph}}\mathbf H^{\text{sph}}) =
  \operatorname{tr}(\mathbf P^{\text{cart}}\mathbf H^{\text{cart}})\) once
  the density and the Hamiltonian are transformed with the correct laws,
  because each contracted pair has matching up/down indices.

Concretely:

| Quantity | Indices | Cart → sph rule |
|---|---|---|
| Basis function itself \(\chi^{\text{sph}}_p\) | one contravariant | \(\sum_\mu C_{p\mu}\,\chi^{\text{cart}}_\mu\) |
| One-electron operator matrix \(M^{\text{sph}}_{pq}\) | two covariant | \(\mathbf C\,\mathbf M^{\text{cart}}\,\mathbf C^{\dagger}\) |
| Density matrix \(P^{\text{sph}}_{pq}\) | two contravariant | \(\mathbf C^{\dagger}{}^{-?}\,\dots\) — see below |
| ERI tensor \((pq\,\vert\,rs)^{\text{sph}}\) | four covariant | one \(\mathbf C\) contracted on each AO index |
| Total energy \(E\) | scalar | basis-invariant |

The density-matrix entry is the subtle one. In an *orthonormal* basis the
distinction between up and down indices collapses (the metric is the
identity), so \(\mathbf P\) and \(\mathbf F\) appear to transform the same
way. The Cartesian basis is *not* orthonormal — its overlap matrix
\(\mathbf S^{\text{cart}}\) plays the role of the metric — and the density
matrix lives on the contravariant side, so the back-projection in the next
subsection uses \(\mathbf C^{\dagger}\) on the *outside* (\(\mathbf P^{\text{cart}} =
\mathbf C^{\dagger}\mathbf P^{\text{sph}}\mathbf C\)) rather than the
\(\mathbf C \dots \mathbf C^{\dagger}\) sandwich that operator matrices use.
The placement of daggers in §"Direct Fock Builds" below is not stylistic; it
is the up/down index pattern made explicit. The same logic is what makes the
quarter-transformation rule for the ERI tensor unique: four covariant AO
indices, one \(\mathbf C\) each, no \(\mathbf C^{\dagger}\) anywhere.

### Implementation Note: Direct Fock Builds and the Projector Identity

There is a subtlety when the two-electron contribution is built *on the fly*
(direct SCF) rather than from a stored, pre-transformed tensor. The on-the-fly
builder naturally produces a Cartesian Fock contribution \(\mathbf G\) from a
Cartesian density. To use it in a spherical calculation, the spherical density
\(\mathbf P^{\text{sph}}\) is pushed back to the Cartesian space, the Cartesian
\(\mathbf G\) is built, and the result is pulled forward again:

\[
\mathbf P^{\text{cart}} = \mathbf C^{\dagger}\mathbf P^{\text{sph}}\mathbf C,
\qquad
\mathbf G^{\text{sph}} = \mathbf C\,\mathbf G(\mathbf P^{\text{cart}})\,\mathbf C^{\dagger}.
\]

Because \(\mathbf G\) (the Coulomb-minus-exchange operator) is linear in the
density and linear in the basis functions, contracting \(\mathbf P^{\text{cart}} =
\mathbf C^{\mathsf T}\mathbf P^{\text{sph}}\mathbf C\) with the Cartesian ERIs
and transforming the resulting \(\mathbf G\) by \(\mathbf C(\cdot)\mathbf C^{\mathsf T}\)
is algebraically identical to contracting \(\mathbf P^{\text{sph}}\) with the
four-index-transformed spherical ERIs (this identity holds by linearity for any
rectangular transform \(\mathbf C\), regardless of whether \(\mathbf C^{\mathsf T}\mathbf C\)
is a projector). The round trip is therefore exact, and the direct and
conventional spherical energies agree to machine precision — a useful invariant
for testing.

### Why Use Spherical Harmonics at All

Several practical advantages follow from discarding the contamination:

- **Correctness against published references.** Basis sets such as `cc-pVNZ`
  are *parameterized* assuming spherical harmonics. Running them as Cartesian
  silently changes the variational space (it adds the contaminating lower-\(L\)
  functions), which shifts total energies, correlation energies, and properties
  away from the literature values everyone else reports. To reproduce standard
  numbers, the basis must be treated as spherical.

- **Smaller working dimension.** The SCF, the density, the orbital set, and —
  most importantly — the \(N^4\) two-electron tensor all shrink from
  \(N_{\text{cart}}\) to \(N_{\text{sph}}\). The saving grows with angular
  momentum: a g-shell drops from 15 functions to 9 (40%), and because the ERI
  tensor scales as the fourth power, even a modest per-shell reduction
  compounds sharply in memory and floating-point cost for large basis sets.

- **No near-linear-dependence from contamination.** The \(r^2\)-type
  contaminants of different shells on the same atom are nearly parallel
  (they are all "an \(s\) function in disguise"). Keeping them can make the
  Cartesian overlap matrix ill-conditioned, threatening the
  \(\mathbf S^{-1/2}\) orthogonalization. Projecting them out improves the
  conditioning of the working basis.

- **Cleaner symmetry and angular labeling.** Each spherical function carries a
  definite \((L, m)\) label, which maps directly onto the irreducible
  representations used by point-group machinery and onto the angular characters
  chemists reason about (\(p_x, d_{z^2}, \ldots\)). Cartesian contaminants have
  no clean angular label.

The cost of all this is a single fixed matrix multiply applied to integrals that
were going to be computed anyway — a negligible overhead compared to building
the integrals themselves, and one that *reduces* the cost of everything
downstream.

---

## 11. Rys Quadrature

This chapter starts with method-level theory. The implementation-file table and
backend-selection discussion later in the section describe Planck's current
integral stack.

### The Basic Idea

The Obara-Saika VRR builds an \((L+1)\)-deep stack of auxiliary integrals at
each auxiliary order \(m\). For high-angular-momentum quartets (d+d, f+p, …)
the stack grows large, and intermediate storage dominates the cost. The Rys
quadrature method avoids auxiliary-order recursion entirely by converting the
Boys function integral into a discrete sum:

\[
F_m(T) = \int_0^1 t^{2m}\, e^{-T t^2}\, dt
       = \sum_{r=1}^{n} w_r(T)\, \bigl[t_r^2(T)\bigr]^m
\]

where \(\{t_r^2, w_r\}\) are the Rys roots (squared) and weights, which depend
on the Boys argument \(T = \rho\,|\mathbf{PQ}|^2\). When this representation
is substituted into the ERI expression, the integral factorizes into independent
1D integrals in \(x\), \(y\), and \(z\) for each quadrature point \(r\).

### Number of Roots

For a quartet with total angular momentum \(L = l_A + l_B + l_C + l_D\), the
exact number of Rys roots required is:

\[
n = \left\lfloor \frac{L}{2} \right\rfloor + 1
\]

Implementations commonly tabulate or support roots up through the angular
momenta relevant to their target basis sets. For S, P, D, F, G shells the root
counts are:

| Shell quartet | L | Roots |
|---|---|---|
| (ss∣ss) | 0 | 1 |
| (sp∣ss) | 1 | 1 |
| (pp∣ss) | 2 | 2 |
| (pp∣pp) | 4 | 3 |
| (dd∣ss) | 4 | 3 |
| (dd∣pp) | 6 | 4 |
| (dd∣dd) | 8 | 5 |
| (ff∣dd) | 10 | 6 |

### Root Finding

Computing the roots and weights for a given \(T\) is the central numerical
challenge. A common strategy is:

**One-root case**: For \(n = 1\), use the exact closed-form one-point rule,
\(w_1 = F_0(T)\), \(t_1^2 = F_1(T)/F_0(T)\). Below \(T = 1\) both moments come
from the positive series given below. The closed form
\(F_1 = (F_0 - e^{-T})/(2T)\) subtracts two nearly equal numbers there and
loses digits (1.3e-10 relative at \(T = 2\times10^{-6}\)).

**General case**: for \(n > 1\) the rule is the \(n\)-point Gauss rule of
the measure \(e^{-Tt^2}\,dt\) on \([0,1]\), in the variable \(u = t^2\).
Every Gauss rule comes from the three-term recurrence of the measure's
orthogonal polynomials: its coefficients \(\alpha_k, \beta_k\) form a
symmetric tridiagonal (Jacobi) matrix \(\mathbf J\) whose eigenvalues are
the roots. The question is how to get \(\alpha_k, \beta_k\) accurately, and
then how to make the result fast.

**Not from moments.** The textbook route builds the recurrence from the
moments \(F_0, \dots, F_{2n-1}\). That problem is ill-conditioned (it goes
through a Hankel matrix), and it fails in an instructive way. Such a rule
reproduces its moments well, to \(\le 5\times10^{-11}\) here, yet its
individual roots and weights were off by up to \(10^{-7}\) at \(n = 8\) and
\(8\times10^{-3}\) at \(n = 11\). For an integral that is harmless, because
an integral only sees \(\sum_r w_r P(u_r)\) for a polynomial \(P\), which
is a combination of moments. For anything that uses the nodes themselves,
such as fitting them as functions of \(T\), it is fatal. Planck used this
route until 2026-10-25.

**Discretized Stieltjes** (Gautschi). Replace the measure by a fine
quadrature, here 60 panels of 20-point Gauss–Legendre in \(t\), and run the
Stieltjes procedure on that discrete measure: \(\alpha_k\) and \(\beta_k\)
are ratios of sums \(\sum_j W_j\,p_k(u_j)^2\) and
\(\sum_j W_j\,u_j\,p_k(u_j)^2\) of positive terms, with each \(p_k\)
evaluated by the recurrence at the 1200 grid points. No moments appear,
so there is nothing ill-conditioned to amplify. Two details carry the
accuracy:

- **Compensated sums.** Summed naively over 1200 points, the inner products
  carry about \(\sqrt N\,\varepsilon \approx 10^{-14}\) of rounding noise,
  and it shows up as noise in the nodes. Neumaier summation brings the
  generator to \(\le 1.4\times10^{-15}\) for \(n \le 5\). This matters on
  Apple silicon in particular, where `long double` is the same 53-bit
  `double`. No part of Planck's Rys code may rely on extended precision.
- **Christoffel weights.** The weights come from
  \(w_r = 1 / \sum_k \hat p_k(u_r)^2\) over the orthonormal polynomials,
  rather than from the eigenvectors of \(\mathbf J\) (the Golub–Welsch
  formula), whose error grows as \(\varepsilon\) over the gap between
  neighbouring roots.

This generator costs about 30 µs per call at \(n = 11\). It is the
reference (`rys_roots_weights_reference`), not what integrals call.

**What integrals call** is cheap because the rule is a smooth function of
\(T\) alone:

- For \(T \ge 35 + 7n\) the upper limit of the integral stops mattering
  (\(e^{-T}\) is below roundoff), and substituting \(x = T u\) turns the
  measure into the generalized Laguerre weight \(x^{-1/2} e^{-x}\) on
  \([0, \infty)\). So the roots are \(x_i / T\) and the weights
  \(\lambda_i / (2\sqrt T)\), with \(x_i, \lambda_i\) the \(n\)-point
  Gauss–Laguerre (\(\alpha = -\tfrac12\)) rule, computed once.
- Below that, each root and weight is a degree-13 Chebyshev interpolant on
  unit segments of \(T\), built from the reference the first time each
  \(n\) is used (0.01–0.04 s). One Clenshaw pass evaluates all \(2n\)
  functions together.

The fast rule matches the reference to \(\le 6\times10^{-15}\) for
\(n \le 5\) and \(4\times10^{-14}\) at \(n = 11\), and costs 32–43 ns per
call for every \(n\). The moment solver it replaced cost 0.46–3.0 µs.

**What that bought.** The root finder had been a large share of every Rys
integral. `planck-auto-dispatch-benchmark`, one thread, the same build with
only `rys_roots.cpp` swapped, Rys time per shell quartet summed over all six
calibration cases:

| total \(L\) | roots | before / µs | after / µs | speedup |
|---|---|---|---|---|
| 0 | 1 | 3.39 | 3.47 | 0.98× |
| 1 | 1 | 2.12 | 2.16 | 0.98× |
| 2 | 2 | 5.59 | 1.49 | 3.75× |
| 3 | 2 | 3.20 | 1.03 | 3.12× |
| 4 | 3 | 3.90 | 0.88 | 4.45× |
| 6 | 4 | 3.06 | 0.83 | 3.68× |
| 8 | 5 | 2.71 | 0.96 | 2.82× |
| 10 | 6 | 3.09 | 1.38 | 2.23× |
| 12 | 7 | 4.24 | 2.37 | 1.79× |
| 14 | 8 | 6.64 | 4.17 | 1.59× |
| 16 | 9 | 9.95 | 6.66 | 1.49× |

Nothing changes at \(L \le 1\), where one root uses the closed form. The gain
peaks at \(L = 2\)–6, where finding the roots was most of the integral, and
shrinks at high \(L\), where the recurrences and the 6D accumulation dominate.
OS and HGP, which never call the root finder, measured 0.94–1.02× in the same
runs, so the difference is the roots and nothing else. Per basis the
geometric mean over buckets is 2.1× (STO-3G) to 3.2× (cc-pVDZ, cc-pVTZ).

End to end, `engine rys`, four threads, best of three, energies identical:
ethylene/cc-pVDZ 1.55 → 0.70 s (2.2×) and two waters in cc-pVTZ
241 → 69 s (3.5×). `engine auto` on four waters in cc-pVDZ is unchanged
(0.83 s both), as it should be: Auto's direct Fock build uses the closed
forms and the HGP block kernel, not Rys. Even at 69 s, an explicit Rys run is
far slower than Auto on the same system, because Rys still evaluates one
Cartesian component at a time. The Rys *block* kernel built on this root
finder is "The 2D Rys Block Kernel", below. On the old finder it could not
have won, since a four-root call alone (1.08 µs) cost more than libcint's
whole \((pp|dd)\) quartet (0.65 µs).

#### Pitfall: upward Boys recursion, and how it went unnoticed

The moment-based solver described above is gone, but the defect that
exposed it is worth keeping.

The upward recursion
\(F_k = \big((2k-1)F_{k-1} - e^{-T}\big)/(2T)\) multiplies whatever error
\(F_{k-1}\) carries by \((2k-1)/(2T)\) at every step. Over \(m\) steps the
error in \(F_0\) is amplified by \(\prod_{k=1}^{m} (2k-1)/(2T)\): harmless
once \(T \ge m\), catastrophic when \(T\) is small and \(m\) large. An
\(n\)-root rule needs moments up to \(F_{2n-1}\), so eleven roots need
\(F_{21}\).

Planck's solver used to switch to upward recursion at \(T = 1\). For
\(T \in [1, \sim 5]\) the high moments then had no correct digits, and the
rules for \(n \ge 7\) roots had weights that did not even sum to \(F_0\);
\(n = 4\)–6 were degraded to between \(5\times10^{-12}\) and
\(5\times10^{-8}\). The fix was the positive-term series
\(F_m(T) = e^{-T}\sum_{n\ge0} (2T)^n / \big((2m+1)(2m+3)\cdots(2m+2n+1)\big)\)
below \(T = m\), where upward recursion is unstable. It stayed hidden for a
reason worth remembering. Every test checked Rys against
itself (box invariance) or against other engines on low-\(L\) molecules
(\(n \le 5\)). The one high-\(L\) Rys case is a single neon atom, where
every quartet sits on one centre, so \(\mathbf P = \mathbf Q\) and
\(T = 0\). The window was never entered. The test that found it,
`planck-rys-roots`, checks the rule against an independent reference
instead: an \(n\)-point rule must reproduce \(F_0, \dots, F_{2n-1}\), with
the moments from an independent quadrature. The recursion-broken solver
failed it from \(n = 1\) to a 1.6e2 error at \(n = 11\). The current rule
passes at 4e-14 to 1.0e-13. The same test also checks the fast rule
against the reference at every segment boundary.

The broader lesson: **reproducing the moments is not the same as getting
the nodes right**. The repaired moment solver passed the moment check while
its nodes were off by up to \(8\times10^{-3}\). That only came out when its
nodes were compared with the large-\(T\) asymptote, a check that does not
go through moments at all.

### The Rys 1D VRR

For each Rys root \(u = t_r^2\), the ERI factorizes into three independent 1D
integrals. Each 1D table \(I[a][c]\) is filled by its own three-term recursion:

\[
I[0][0] = 1 \qquad\text{(seed)}
\]

*Bra increment* (\(c = 0\)):

\[
I[a+1][0] = C_{00}\, I[a][0] + a\, B_{10}\, I[a-1][0]
\]

*Ket increment* (general \(a\)):

\[
I[a][c+1] = D_{00}\, I[a][c] + c\, B_{01}\, I[a][c-1] + a\, B_{00}\, I[a-1][c]
\]

The root-dependent coefficients are:

\[
B_{00} = \frac{u}{2\delta}, \qquad
B_{10} = \frac{1}{2\zeta}\left(1 - \frac{\eta}{\delta} u\right) = \frac{1}{2\zeta} - \frac{\eta}{\zeta} B_{00}, \qquad
B_{01} = \frac{1}{2\eta}\left(1 - \frac{\zeta}{\delta} u\right) = \frac{1}{2\eta} - \frac{\zeta}{\eta} B_{00}
\]

\[
C_{00} = (P_q - A_q) + u\,(W_q - P_q), \qquad
D_{00} = (Q_q - C_q) + u\,(W_q - Q_q)
\]

where \(\delta = \zeta + \eta\), \(\mathbf W = (\zeta\mathbf P + \eta\mathbf Q)/\delta\) is the
weighted Gaussian product center, and \(q\) is the Cartesian direction. As
\(u \to 0\) the root sits at the A-center (\(C_{00} \to P_q - A_q\)); as
\(u \to 1\) the root sits at the W-center. These recurrences are then evaluated
independently for the \(x\), \(y\), and \(z\) directions.

### 6D Accumulation and HRR

After running the 1D recurrence for all three Cartesian directions, the 3D
outer product is accumulated into a six-index buffer:

\[
W[a_x][a_y][a_z][c_x][c_y][c_z]
  \mathrel{+}= w_r \cdot I_x[a_x][c_x] \cdot I_y[a_y][c_y] \cdot I_z[a_z][c_z]
\]

This sum runs over all \(n\) roots. After the root loop the buffer holds
\((a\,0\,|\,c\,0)\) intermediates analogous to those produced by the OS VRR.
A practical implementation stores this accumulated Rys intermediate in a
reusable six-index work buffer. Because the root sum needs only the spatial
slice and not the extra auxiliary-order dimension of OS, the scratch pattern is
typically simpler than in a deep VRR stack.

Angular momentum is then transferred to the second center of each shell pair
using the same HRR as the OS path, first on the bra pair and then on the ket
pair. The contracted ERI is obtained by summing the primitive results over all
\((\alpha, \beta)\) and \((\gamma, \delta)\) primitive pairs.

This is how Planck's per-component Rys path works, and it is the expensive
order. Summing the roots *before* the HRR makes the HRR run on the full 6D
product. A hoisted version that builds the 6D box once per shell quartet is
still 50–210× libcint on high-\(L\) blocks.

### The 2D Rys Block Kernel

The 3D outer product factorizes per root, so the horizontal transfer can
too. Each root's \(x\), \(y\) and \(z\) tables carry their own HRR, and the
roots are summed last. This is libcint's formulation, and Planck's
`RysBlockKernel` (`src/integrals/rys_block_eri.h`) follows it. For each
primitive quartet and each root \(r\), and on each axis \(q\):

1. **VRR**, the 1D table \(I_q[e][f]\) for \(e \le l_A + l_B\),
   \(f \le l_C + l_D\) (the recurrence above).
2. **Bra HRR**, in one dimension:
   \(I_q(a, b{+}1 \mid f) = I_q(a{+}1, b \mid f) + (A_q - B_q)\, I_q(a, b \mid f)\).
3. **Ket HRR**, the same with \(C_q - D_q\), giving
   \(I_q(a, b \mid c, d)\) for \(a \le l_A\), \(b \le l_B\), \(c \le l_C\),
   \(d \le l_D\).

Then every Cartesian component is a short sum over roots:

\[
(a\,b \mid c\,d) \mathrel{+}= \sum_{r=1}^{n} w_r\,
  I_x^{(r)}(a_x, b_x \mid c_x, d_x)\,
  I_y^{(r)}(a_y, b_y \mid c_y, d_y)\,
  I_z^{(r)}(a_z, b_z \mid c_z, d_z)
\]

with \(w_r\) the Rys weight times the primitive prefactor and contraction
coefficients.

**Why it is cheaper.** For \((dd|dd)\) each axis table has
\(3^4 = 81\) entries per root, and there are \(n = 5\) roots. The table work
is about 1.6k operations. The assembly is
\(1296 \text{ components} \times 5 \text{ roots} \times 3\), about 19k.
HGP's block kernel builds a 3675-entry \([e0|f0]^{(m)}\) table and then a
full 6D HRR. With one primitive quartet nothing amortizes that, while the
Rys form never touches a 6D object until the final sum.

**Measured** on the fifteen costliest one-primitive classes at total
\(L \ge 4\), 2 H2O / cc-pVTZ, one thread:

| kernel | time | per class |
|---|---|---|
| HGP block | 0.0511 s | — |
| Rys2D block | 0.0255 s | 1.70–2.39× faster than HGP |
| libcint 6.1.3 | 0.0106 s | 2.3–2.6× faster than Rys2D |

It agrees with the HGP block to \(\le 2.7\times10^{-14}\) and with libcint to
\(\le 8.1\times10^{-14}\), relative to the largest value per
contraction-depth group, over every class on water 6-31G through cc-pVTZ.

**Where it loses: contraction.** HGP contracts its primitive tables
*before* the HRR, so a deeper contraction costs it one more VRR pass and no
more HRR. The Rys form runs its tables *and* its assembly per primitive
quartet, so its cost grows with the number of primitive quartets \(K\). The
crossover (HGP time / Rys2D time; above 1 means Rys2D wins), 2 H2O /
cc-pVTZ:

| \(K\) \ total \(L\) | 2 | 4 | 6 | 7 | 9 | 11 |
|---|---|---|---|---|---|---|
| 1 | 0.82 | 1.29 | 1.90 | 2.29 | 2.38 | 2.56 |
| 3 | 0.39 | 0.55 | 0.86 | 1.16 | 1.32 | – |
| 9 | 0.29 | 0.40 | 0.63 | 0.89 | – | – |
| \(\ge 24\) | \(\le 0.22\) | \(\le 0.31\) | \(\le 0.51\) | 0.69 | – | – |

So the two kernels split the work instead of one replacing the other. Rys2D
takes one-primitive blocks at \(L \ge 4\), and three-quartet blocks at
\(L \ge 7\). HGP keeps everything contracted, and the closed forms keep
\(L \le 3\). cc-pVTZ-and-larger bases have uncontracted polarization
shells, so that is where the gap was. Auto chains the three
(`src/integrals/auto_block_eri.h`). The Rys kernel runs in a `crossover`
mode that declines every other block, and the HGP block kernel behind it
takes those. Measured on whole SCF runs (RHF, direct, best of three):

| basis | per-iteration speedup | energies |
|---|---|---|
| cc-pVTZ, 1–3 waters | 1.11–1.16× | identical, same iterations |
| cc-pVDZ, 4 and 8 waters | 1.01–1.04× | identical |
| 6-31G\*, 4 and 12 waters | 0.99–1.01× | identical |

The whole build gains about 1.15×, not 2×, because Rys2D halves only the
blocks it takes; contracted blocks stay on HGP. Pople bases are untouched,
as they must be (`docs/ERI_KERNEL_VS_LIBCINT.md` §4).

**Lessons from tuning it.** Only one of five layout changes paid, and it
was not one the operation count pointed to. Splitting the time with early
returns inside `prepare` showed that 1.0 µs of a 5 µs \((dd|dd)\) block went
on recomputing each component's table offsets from the shells' component
views. Those offsets depend only on the class \((l_A, l_B, l_C, l_D)\),
because a shell's Cartesian components come in a fixed order per \(L\).
Caching them per class took the kernel from 1.66× to 2.00× over HGP. Four
other changes were slower or no better:
- folding the weight into one table;
- a compile-time root count;
- building the tables for all roots at once;
- putting roots in the outer loop.

With three to five roots, a loop over the roots is too short to unroll or
vectorize profitably. Two measurement pitfalls also came up:
- **A probe can time itself.** An environment switch read with `getenv`
  inside a loop condition made the kernel look 10× slower. Read such
  switches once.
- **A fixture can be blind to a term.** In 6-31G\*, hydrogen has no p
  shell. So every pair with \(l_B > 0\) has \(A = B\) or a hydrogen s on
  B, and the bra HRR always multiplies a zero distance. A sign error in
  \(A - B\) passes the gate there and fails it at 2.5 in cc-pVDZ.

### Auto-Dispatch: Calibrated Per-Bucket Engine Selection

When the user requests `engine auto`, every contracted shell quartet is routed
to whichever integral engine is empirically fastest for that quartet's
angular-momentum bucket \((L_{AB}, L_{CD})\), where
\(L_{AB} = l_A + l_B\) and \(L_{CD} = l_C + l_D\). Which engine that is has
changed twice as the engines themselves were optimized, and the calibration
machinery is built so the rule tracks those changes automatically rather than
being hand-maintained. This section describes both the current data and how the
rule is derived from it.

#### Why a fitted rule and not an analytic flop count

The textbook approach picks OS-vs-Rys per quartet from an analytic operation
count: Rys overhead is fixed per root (\(n = \lfloor L/2\rfloor + 1\) roots),
while the OS auxiliary stack grows with total angular momentum, so the two
cross somewhere in the middle. That picture is *qualitatively* right but
quantitatively useless once a third engine (HGP) and two rounds of engine
optimization enter, because the real cost surface is set by memory-traffic and
loop-structure effects (HRR hoisted out of the primitive loop, per-quartet
scratch reuse) that a flop count does not model. Planck therefore **measures**
the cost surface and fits the dispatch rule to it.

The harness `tests/auto_dispatch_benchmark.cpp` times all three engines on
every populated bucket across six (molecule, basis) cases, writing
`docs/auto_dispatch_timings.csv`:

| Case | Buckets | Reach |
|---|---|---|
| water / STO-3G | 9 | \(L_{AB} + L_{CD} \le 4\) |
| water / 6-31G(d) | 25 | \(L_{AB} + L_{CD} \le 8\) |
| water / cc-pVDZ | 25 | \(L_{AB} + L_{CD} \le 8\) |
| water / cc-pVTZ | 49 | \(L_{AB} + L_{CD} \le 12\) |
| helium / cc-pVQZ | 49 | \(L_{AB} + L_{CD} \le 12\) |
| helium / cc-pV5Z | 81 | \(L_{AB} + L_{CD} \le 16\) |

`scripts/fit_auto_dispatch.py` then derives the rule **directly from the data**:
for each \((L_{AB}, L_{CD})\) bucket it takes the median per-quartet time across
the six cases and assigns the bucket to the engine with the lowest median. There
are no hard-coded angular-momentum inequalities — the region map *is* the
per-bucket median-winner table. The fitter emits `docs/auto_dispatch_fit.json`
(the `region_table`, the per-bucket medians, and a generated C++ lookup) and
`docs/auto_dispatch_curves.svg`. When an engine is later optimized, re-running
the benchmark and the fitter moves the region boundaries on their own; the
self-deriving fitter was introduced precisely so the rule survives engine work
without manual edits.

![Per-quartet build time (ms) versus L_AB + L_CD for HGP, Rys, and OS, across the six calibration cases.](auto_dispatch_curves.svg)

#### The current cost surface

The data below is the median of 9 benchmark runs at 10 000 sampled quartets per
bucket, refit on 2026-10-26. That was after HGP's batched Boys calls and the
fast Rys root finder (Root Finding, above), and both HGP and OS already had
their HRR hoisted to the contracted shell-quartet level (the "A4"
rearrangement: VRR per primitive pair, HRR once per quartet; see §12).
Cross-case median per-quartet build times, in microseconds (lower is faster),
with the engine the fitted rule assigns:

| \(L_{AB}, L_{CD}\) | HGP / µs | Rys / µs | OS / µs | Rule pick |
|---|---:|---:|---:|---|
| 0, 0 | **0.69** | 2.49 | 0.81 | HGP |
| 0, 1 / 1, 0 | **0.60 / 0.54** | 1.74 / 1.77 | 0.71 / 0.67 | HGP |
| 1, 1 / 2, 0 | **0.53 / 0.46** | 1.63 / 1.62 | 0.63 / 0.59 | HGP |
| 2, 2 | **0.48** | 1.02 | 0.53 | HGP |
| 3, 3 | **0.43** | 0.76 | 0.51 | HGP |
| 4, 4 | **0.51** | 0.71 | 0.66 | HGP |
| 5, 5 | **1.12** | 1.37 | 1.37 | HGP |
| 6, 6 | **2.39** | 2.49 | 2.83 | HGP |
| 2, 8 | 1.03 | **0.99** | 1.16 | Rys |
| 5, 8 | 3.37 | **2.58** | 3.79 | Rys |
| 7, 7 | 5.38 | **4.74** | 5.78 | Rys |
| 7, 8 | 7.30 | **5.53** | 8.12 | Rys |
| 8, 8 | 9.92 | **7.23** | 10.81 | Rys |

Across all 81 buckets the median-winner counts are **HGP 67, Rys 14, OS 0**:

1. **HGP wins the entire low- and mid-L bulk** (67 buckets), including the
   \(L_{AB}+L_{CD}\le 1\) corner that older schemes handed to Rys. At the
   d-shell sweet spot \((2,2)\) it is 2× faster than Rys and about 10 %
   faster than OS.
2. **Rys owns 14 buckets in the high-L corner**, those with
   \(L_{CD} = 8\) from \(L_{AB} = 2\) up, \(L_{CD} = 7\) from
   \(L_{AB} = 4\) up, and \((7,6)\), \((8,6)\): \((2,8)\), \((3,8)\),
   \((4,7)\), \((4,8)\), \((5,7)\), \((5,8)\), \((6,7)\), \((6,8)\),
   \((7,6)\), \((7,7)\), \((7,8)\), \((8,6)\), \((8,7)\), \((8,8)\).
   It wins by up to 1.37× (\((8,8)\): 7.23 against HGP's 9.92 µs). Some
   cells are close: \((2,8)\) by 3 %, \((8,6)\) by 2 %. Only one
   calibration case reaches \(L_{AB}+L_{CD} \ge 11\) (helium/cc-pV5Z), so
   most of this corner rests on one molecule.
3. **OS wins nothing.** Its 13-bucket corner was a margin of a few percent
   over HGP; HGP's 1.1× from batched Boys calls took the low end of it, and
   Rys took the rest. OS stays in the code as an explicit engine and as the
   reference the comparators check against.

The median gate is clean: the fitted rule disagrees with the per-bucket median
winner in **0 of 81** buckets. Of 238 case-rows, three disagree, all ties the
median correctly does not flip: helium/cc-pVQZ and water/cc-pVTZ \((5,6)\)
(Rys by 0.07 % and 1.3 %), and water/STO-3G \((1,2)\) (OS by 4.3 %, a
sub-microsecond bucket). Mean overhead against the per-case winner is 0.02 %.

#### How the rule evolved (and why this matters pedagogically)

This is a good illustration of why a dispatch rule must be re-measured, not
reasoned about once:

- **Two engines, pre-HGP-A4.** OS-vs-Rys only; Rys won the very-low-L corner and
  the rule was an analytic crossover.
- **Two engines, post-HGP-A4.** HGP's HRR hoist made it the broad winner and
  *took the low-L corner away from Rys*. The rule collapsed to "Rys iff
  \(L_{AB}+L_{CD}\le 1\), else HGP"; OS dropped out of the menu.
- **Three engines, post-OS-A4.** The same A4 hoist applied to OS
  made OS competitive again in the high-L corner, so OS briefly re-entered with
  13 buckets, and re-measurement showed HGP — not Rys — is actually fastest at
  \((0,0)/(0,1)/(1,0)\). The rule became three-way.

- **Rys returns (refit 2026-10-26, current data).** Neither Rys's recurrences nor OS changed.
  What changed is the Rys root finder, which used to cost 0.5–3 µs per call
  and now costs 30–40 ns, plus a 1.1× gain for HGP from batched Boys calls.
  Rys took 12 of OS's 13 high-L buckets and one of HGP's, and HGP took the
  other two. OS left the menu again. The cheapest part of an algorithm on
  paper (finding n roots of a polynomial) had been deciding where the whole
  engine was competitive.

Each transition moved the boundaries in a way the previous analytic argument did
not predict, which is exactly why the fitter derives the regions from measured
medians rather than from a formula.

#### Runtime implementation

The runtime consumes the fitted three-way `region_table` directly.
`src/integrals/rys.cpp` holds it as a dense constexpr lookup
`kAutoEngine[L_AB][L_CD]` — copied verbatim from the fitter's generated C++ in
`docs/auto_dispatch_fit.json` — and `_auto_engine(L_AB, L_CD)` indexes it
(clamping \(L\) beyond the benchmarked reach to the table edge). The
per-component dispatcher `_auto_contracted_eri` switches on the result and calls
the OS, HGP, or Rys contracted-ERI entry accordingly:

```cpp
switch (_auto_engine(L_AB, L_CD)) {
case IntegralMethod::RysQuadrature:  return RysQuad::_rys_contracted_eri(...);
case IntegralMethod::ObaraSaika:     return ObaraSaika::_contracted_eri_elem(...);
default:                             return HeadGordonPople::_contracted_eri_elem(...);
}
```

**Where the table still decides, and where it no longer does.** The table
was built for a world in which every engine returned one Cartesian component
per call. That world survives in two places, and in both the table chooses
the engine per quartet:

- **The stored ERI tensor.** `_compute_2e_auto` (conventional SCF, MP2, CC,
  CASSCF) and the two-phase Fock builds that contract it
  (`_compute_2e_fock_auto`, `_compute_2e_fock_uhf_auto`). For Coulomb quartets
  with \(L \le 12\), `_compute_2e_auto` first routes through `AutoTensorBlocks`
  / `auto_block_kernel()` (closed forms, Rys2D, HGP block), bypassing
  `kAutoEngine`. When the block chain declines (screened kernels or \(L > 12\)),
  **both** HGP-chosen and Rys-chosen quartets use their hoisted block fast paths
  (`HeadGordonPople::_contracted_eri_block_hoisted_views` and
  `RysQuad::_contracted_eri_block_hoisted_views`); only an OS-chosen quartet
  would fall back to `_auto_contracted_eri` (and OS currently has 0 buckets in
  `kAutoEngine`).
- **Whatever the block kernels decline** in the memory-direct Fock build
  (§9): screened (range-separated) kernels, and shell quartets with total
  \(L > 12\).

Everything else in the direct build no longer consults the table. Every
Coulomb shell quartet with total \(L \le 3\) goes to the closed forms. Above
that, a one-primitive block (or a three-quartet block at \(L \ge 7\)) goes to
the 2D Rys block kernel, and every other block with \(L \le 12\) to the HGP
block kernel (`src/integrals/auto_block_eri.h`). With symmetric
densities, the whole block is then digested at once ("Digesting a whole block
at once"). Since direct SCF and every DFT J/K build use this path, the table
now governs only a minority of Auto's work. The analytic gradient uses the
same Rys2D/HGP split for its derivative block kernels (§14), where it was
re-measured and also won.

The engines return identical integrals, so between them the table is purely a
speed choice. The block kernels and dense digestion agree with the engines to
about \(10^{-15}\)–\(10^{-13}\) in \(\mathbf G\) but are not bitwise-identical,
so `engine auto` matches an explicit engine to machine precision rather than
bit for bit. The `engine_scf_energy_compare.py` comparator checks this
(OS == HGP == Rys == Auto to `0.000e+00 Eh` at printed precision), including a
He₂/cc-pV5Z case whose \(L > 12\) quartets reach the corner where the table
picks Rys (the high-L buckets listed above).

When an engine is re-optimized: re-run `planck-auto-dispatch-benchmark`, re-run
`scripts/fit_auto_dispatch.py`, then paste the regenerated table from
`docs/auto_dispatch_fit.json`'s `rule_in_code` into `kAutoEngine`. The table is
kept verbatim (not reduced to inequalities) precisely so this step is a
mechanical copy with no risk of drift.

### Implementation Files

| File | Role |
|---|---|
| `src/integrals/rys.h` | Public API: `_compute_2e`, `_compute_2e_fock`, `_compute_2e_fock_uhf`, and `_auto` variants |
| `src/integrals/rys.cpp` | 6D HRR (`_rys_hrr_ab`, `_rys_hrr_cd`), primitive and contracted ERI, Schwarz table, Fock builders, three-way auto-dispatch table + selector (`kAutoEngine`, `_auto_engine`) |
| `src/integrals/rys_detail.h` | Shared with the block kernel: primitive-pair geometry (`_rys_eri_prep`), the 1D VRR (`_rys_vrr_1d`), the screened-kernel map |
| `src/integrals/rys_block_eri.h` | `RysBlockKernel`: the 2D block kernel (per-root, per-axis HRR, then the root sum); `crossover` mode for Auto |
| `src/integrals/auto_block_eri.h` | The Auto block-kernel chain: closed forms, Rys2D, HGP block |
| `tests/eri_class_share_benchmark.cpp` | `--k2`: Rys2D against the HGP block and libcint per class, the accuracy gate, and the K by L crossover table |
| `src/integrals/rys_roots.h` | `rys_roots_weights` declaration; exact 1-point formula `rys_1pt` |
| `src/integrals/rys_roots.cpp` | Fast rule: Chebyshev segment fits below T = 35 + 7n, Laguerre(−½) asymptote above; reference: discretized Stieltjes with compensated sums and Christoffel weights (`rys_roots_weights_reference`) |
| `tests/rys_roots.cpp` | `planck-rys-roots`: moments against quadrature, large-T scaling, fast rule against the reference |
| `tests/auto_dispatch_benchmark.cpp` | Per-bucket timing harness that produces `docs/auto_dispatch_timings.csv` |
| `scripts/fit_auto_dispatch.py` | Fitter that consumes the CSV and emits `docs/auto_dispatch_fit.json` and `docs/auto_dispatch_curves.svg` |

---

## 12. The Head-Gordon-Pople (HGP) Integral Scheme

The Head-Gordon-Pople scheme (Head-Gordon and Pople, *J. Chem. Phys.* **89**,
5777, 1988) is a reorganization of the Obara-Saika recurrence for two-electron
integrals over contracted Gaussians. It produces the same contracted ERI as the
plain OS recurrence but rearranges the work so that the most expensive
recurrences are evaluated at the *uncontracted* (primitive) level and the
cheapest ones at the *contracted* (shell-pair) level. For routine
small-to-medium angular momentum, HGP is typically the fastest practical
analytic scheme for general contracted Gaussians and is the path most modern
codes default to for low-to-medium \(L\).

### Why HGP and not just Obara-Saika

In the plain OS treatment of an ERI block \([ab|cd]\), every recurrence step —
the vertical recursion (VRR) that builds angular momentum on the bra and ket
*Gaussian-product* centers, and the horizontal recursion (HRR) that transfers
angular momentum from one shell of a pair to the other — operates on integrals
that depend on the primitive exponents \(\alpha_a, \alpha_b, \alpha_c,
\alpha_d\). Both the VRR and the HRR are therefore *inside* the four nested
primitive loops, and their cost is multiplied by the contraction depths
\(K_a K_b K_c K_d\).

Head-Gordon and Pople observed that the HRR is purely *geometric*: the recurrence

\[
(a\,b{+}1_i\,|\,cd) = (a{+}1_i\,b\,|\,cd) + (A_i - B_i)\,(ab\,|\,cd)
\]

involves only the constant inter-center displacements \(\mathbf A - \mathbf B\)
and \(\mathbf C - \mathbf D\). It does **not** depend on the primitive
exponents. The HRR can therefore be *moved outside* the primitive contraction
loops and applied once at the contracted level. The expensive
exponent-dependent VRR is still done inside the primitive loop, but only on the
"reduced" angular-momentum block \((a\,0\,|\,c\,0)\) — i.e. with the second
center of each pair held at \(L = 0\). The HRR after contraction then transfers
angular momentum to centers B and D.

The practical consequences are:

- VRR work is done only for shells of total angular momentum
  \((l_a+l_b,\,l_c+l_d)\) on one center per pair, not for the full
  \((a,b,c,d)\) block.
- HRR work is paid only once per *contracted* shell quartet, not once per
  primitive quartet.
- The VRR table built inside the primitive loop is much smaller, which keeps
  scratch storage and memory traffic low.

For deeply contracted bases (e.g. STO-3G, 6-31G(d), cc-pVXZ) the HGP rearrangement
is a substantial speedup over a "naive" OS implementation, while remaining
numerically equivalent.

### Algorithmic Skeleton

For each contracted shell quartet \((AB|CD)\) with total angular momentum
\(L_{AB} = l_a + l_b\), \(L_{CD} = l_c + l_d\), the HGP algorithm proceeds in
three phases:

1. **Primitive VRR (inside the contraction loop).** For every primitive pair
   \((p_{AB}, p_{CD})\), build the auxiliary table
   \([a\,0\,|\,c\,0]^{(m)}\) for \(0 \le |a| \le L_{AB}\),
   \(0 \le |c| \le L_{CD}\), \(0 \le m \le L_{AB}+L_{CD}\), starting from the
   Boys seed
   \[
   [0\,0\,|\,0\,0]^{(m)} =
     \frac{2\pi^{5/2}}{\zeta\,\eta\sqrt{\zeta+\eta}}\,
     e^{-\mu_{AB} R_{AB}^2 - \mu_{CD} R_{CD}^2}\,
     F_m\!\left(\tfrac{\zeta\eta}{\zeta+\eta}\,R_{PQ}^2\right).
   \]
   The OS-style VRR is used to grow the bra index \(a\) (with the ket held at
   \(c = 0\)) and then to grow the ket index \(c\). Crucially, this is the
   *only* recurrence run inside the primitive loops.

2. **Contract the auxiliary block.** Multiply each primitive \([a\,0\,|\,c\,0]\)
   by the product of contracted coefficients
   \(d_{a,p}\,d_{b,p}\,d_{c,q}\,d_{d,q}\) and sum into the *contracted*
   reduced-angular-momentum buffer
   \((a\,0\,|\,c\,0)\). The \(m\) auxiliary index is collapsed at \(m=0\)
   before HRR.

3. **Contracted HRR (outside the contraction loop).** Transfer angular momentum
   from \(A \to B\) and from \(C \to D\) using the two purely geometric
   recurrences
   \[
   (ab{+}1_i\,|\,cd) = (a{+}1_i\,b\,|\,cd) + (A_i - B_i)\,(ab\,|\,cd),
   \quad
   (ab\,|\,cd{+}1_i) = (ab\,|\,c{+}1_i\,d) + (C_i - D_i)\,(ab\,|\,cd).
   \]
   The Cartesian displacements \(A - B\) and \(C - D\) are stored once per
   shell pair as static geometric data.

The pseudo-code is:

```
for each ShellPair(AB) in petite list:
    for each ShellPair(CD) with (AB) ≤ (CD):              # canonical loop
        if Q[i,j] * Q[k,l] < tol_eri:  continue           # Schwarz screen
        # ---- VRR + contraction (inside primitive loops) ----
        zero contracted buffer (a 0 | c 0)
        for each primitive pair p in AB:
            for each primitive pair q in CD:
                build [a 0 | c 0]^(m) by OS VRR
                add coeff_AB * coeff_CD * [a 0 | c 0]^(0)
                  to contracted (a 0 | c 0)
        # ---- HRR (outside primitive loops, geometric only) ----
        apply (A-B) HRR to lift  (a 0 | c 0) → (ab | c 0)
        apply (C-D) HRR to lift  (ab | c 0) → (ab | cd)
        scatter (ab|cd) into the eight permutation-equivalent ERI slots
```

### Where the Work Actually Lives

Let \(K\) be a representative contraction depth and \(L\) the total angular
momentum on either side. The dominant counts are:

| Stage | Where | Cost per quartet (order of magnitude) |
|---|---|---|
| Primitive VRR seed (Boys) | inside primitive loop | \(K^4\) |
| OS VRR on \([a 0 | c 0]^{(m)}\) | inside primitive loop | \(K^4 \cdot L_{AB}\, L_{CD}\) auxiliary builds |
| Contract into \((a 0 | c 0)\) | inside primitive loop | \(K^4 \cdot \#(a 0 | c 0)\) |
| HRR \(A \to B\) | once per contracted quartet | \(\#(ab | c0)\) per axis |
| HRR \(C \to D\) | once per contracted quartet | \(\#(ab | cd)\) per axis |

Compared to a naive OS implementation that runs both VRR and HRR inside the
primitive loops, HGP removes a factor of \(K^4\) from the HRR work. For
contraction depths \(K = 3{-}6\) typical of STO-3G through cc-pVTZ, that is a
several-hundred-fold reduction on HRR alone.

### Relationship to OS, Rys, and Auto-Dispatch

HGP and OS are mathematically the same recurrence; HGP is a *factorization*
(VRR-inside, HRR-outside) of OS that is essentially always preferable to the
"both-inside" arrangement for contracted Gaussians. Any implementation already
written in a VRR-then-HRR style can be viewed as performing the same identity;
HGP simply makes the partition between contraction-inside and contraction-outside
work explicit.

HGP and Rys quadrature *are* genuinely different schemes. For high total angular
momentum the OS/HGP scratch buffers grow as the product of all six VRR
extents, while Rys keeps a fixed number of quadrature roots \(n = \lfloor L/2
\rfloor + 1\). The textbook expectation is therefore that hybrid engines prefer
HGP at low-to-medium \(L\) and Rys at high \(L\). Planck's *measured*
calibration (§11, 2026-10-26 refit) agrees in shape and is more specific:
**HGP wins 67 of 81 buckets** (including the very lowest), **Rys owns 14
buckets** in the high-\(L\) corner, and **OS wins 0**.

In the memory-direct Fock build none of this per-component comparison
decides much any more. Whole shell quartets go to the three-way
`auto_block_kernel()` chain (`src/integrals/auto_block_eri.h`): closed forms
(\(L \le 3\)), the 2D Rys block kernel (uncontracted / lightly contracted
high-\(L\) quartets, §11), or the HGP *block* kernel (§9), which keeps HGP's
recurrence but runs one primitive pass per shell quartet rather than one per
Cartesian component.

### Screened and Range-Separated Kernels

HGP retains the OS structure of the Boys-function seed, so range-separated
operators (\(\mathrm{erfc}(\omega r_{12})/r_{12}\), \(\mathrm{erf}(\omega
r_{12})/r_{12}\)) drop in exactly as in OS: the long-range damping enters as a
single multiplicative scaling on \(\rho\), on the \(W - P\) and \(W - Q\)
shift vectors, and on the Boys argument. In practice this is bundled as a
\(\{\rho_{\mathrm{eff}}, \text{prefactor scale}, \text{Boys-argument scale}\}\)
triple consumed by the VRR seed, with the unscreened Coulomb kernel as the
identity case.

The same Schwarz inequality
\(|(\mu\nu|\lambda\sigma)| \le \sqrt{(\mu\nu|\mu\nu)}\sqrt{(\lambda\sigma|\lambda\sigma)}\)
applies; the Schwarz table is precomputed by calling the same contracted
ERI kernel on diagonal pairs \((ij|ij)\).

### Symmetry-Reduced HGP

The HGP contracted-ERI kernel composes cleanly with the petite-list /
skeleton-Fock symmetrization scheme described in §8. Pair- and quartet-orbits
under the molecular point group are built once and tagged with their AO
permutation phases; only the canonical representative of each orbit is
evaluated, and the phase-weighted result is then scattered to the orbit's
other quartets. The same signed-AO permutation infrastructure works in both
Cartesian and spherical-harmonic bases — the spherical path inserts the
\(C\)-to-spherical transform on the contracted block just before the scatter,
exactly as in the OS and Rys symmetry-reduced variants.

### HGP vs OS vs Rys in Practice — Measured Timings

The HRR-outside factorization explains why HGP is fast, but not by how much,
because the same factorization can be applied to OS. Once it was (OS builds
its `(a0|c0)` block per primitive pair and runs HRR once per shell quartet,
as HGP does), the gap between the two narrowed to about 1.1–1.3× on the path
where it still matters.

**What this table measures.** `planck-symm-fock-benchmark`
(`tests/symm_fock_benchmark.cpp`) times one Fock build per engine on the same
symmetry-adapted density, in three modes:

- `nosym`: the two-phase build `_compute_2e_fock`, which builds the whole ERI
  tensor and then contracts it, with no symmetry.
- `d2h`: the same with the coordinate-axis operations.
- `full`: the full point-group skeleton, `_compute_2e_fock_symm`.

None of these is the memory-direct (fused) build that direct SCF and DFT use.
The closed forms, the HGP block kernel, lanes and dense digestion (§9) live
only there, so they do not appear here. For Auto, `nosym` and `d2h` go
through the per-bucket table of §11, and `full` reuses the HGP skeleton
loop, which is also what `engine auto` resolves to on the full point-group
path.

Median of 9 runs, OpenMP on, Apple M3, measured 2026-10-22. The fastest engine
in each (case, mode) cell is **bold**:

| Molecule / basis | \(n_b\) | Engine | nosym ms | d2h ms | full ms |
|---|---|---|---|---|---|
| H₂O / STO-3G (C2v, \|G\|=4) | 7 | OS | **0.849** | **0.454** | 0.348 |
| | | Rys | 3.759 | 1.702 | 2.456 |
| | | HGP | 1.022 | 0.760 | **0.306** |
| | | Auto | 1.039 | 0.760 | **0.306** |
| NH₃ / STO-3G (C3v, \|G\|=6) | 8 | OS | **1.100** | **0.731** | 0.364 |
| | | Rys | 4.228 | 2.825 | 2.482 |
| | | HGP | 1.496 | 1.158 | **0.334** |
| | | Auto | 1.489 | 1.143 | **0.334** |
| CH₄ / STO-3G (Td, \|G\|=24) | 9 | OS | **1.608** | **0.729** | 0.398 |
| | | Rys | 5.792 | 2.024 | 2.683 |
| | | HGP | 1.896 | 1.123 | **0.347** |
| | | Auto | 1.873 | 1.096 | **0.347** |
| H₂O / `6-31G**` (C2v) | 25 | OS | 12.049 | **5.412** | 5.477 |
| | | Rys | 51.524 | 17.548 | 35.573 |
| | | HGP | 11.241 | 8.070 | **4.229** |
| | | Auto | **11.189** | 8.341 | **4.229** |
| NH₃ / `6-31G` (C3v) | 15 | OS | 3.006 | **2.014** | 0.991 |
| | | Rys | 10.663 | 6.787 | 6.810 |
| | | HGP | 2.549 | 2.195 | **0.871** |
| | | Auto | **2.516** | 2.123 | **0.871** |
| NH₃ / `6-31G*` (C3v) | 21 | OS | 8.040 | **5.019** | 2.980 |
| | | Rys | 34.440 | 20.353 | 22.334 |
| | | HGP | 8.346 | 7.158 | **2.670** |
| | | Auto | **7.843** | 6.801 | **2.670** |
| NH₃ / `6-31G**` (C3v) | 30 | OS | 18.930 | **12.502** | 5.552 |
| | | Rys | 89.666 | 48.551 | 38.004 |
| | | HGP | **15.693** | 12.811 | **5.487** |
| | | Auto | 15.977 | 13.485 | **5.487** |
| CH₄ / `6-31G**` (Td) | 35 | OS | 28.482 | **13.756** | 6.468 |
| | | Rys | 136.457 | 39.487 | 35.383 |
| | | HGP | **22.932** | 14.828 | **6.053** |
| | | Auto | 25.460 | 13.942 | **6.053** |

Four patterns:

1. **Rys loses every cell.** These bases stop at d functions, and Rys's niche
   in the §11 calibration is the f/g/h tail, which none of them reach. It is
   up to 6× slower here (CH₄ / 6-31G\*\* `nosym`: 136 against 23 ms). **These
   Rys rows predate the new root finder** (2026-10-25, §11 Root Finding),
   which made per-component Rys 2–3× faster at the total L these bases reach
   (L = 2–8: 2.8–4.5×). Expect Rys to stay last here, at roughly 2–3× HGP
   rather than 4–6×; the table has not been re-run.
2. **HGP wins the `full` column on every case, by 1.01–1.30× over OS.** That
   is the mode you run when the full group is available, and the reason
   Auto resolves to HGP on it. The lead is consistent but small, so the
   honest summary is "HGP is a little faster on the symmetry path", not
   "HGP dominates".
3. **Without the full group the ranking is mixed.** OS wins the small STO-3G
   cases and most `d2h` cells; HGP, or Auto picking per bucket, wins the
   larger polarized `nosym` cases. These are near-ties that depend on loop
   structure, and they do not drive any default.
4. **The full group is the bigger lever.** For any one engine, `nosym` →
   `full` gains 2.2–5.5× here, far more than the gap between OS and HGP.
   `d2h` gets only part of that, and on H₂O / 6-31G\*\* OS's `d2h` (5.41 ms)
   even edges out its own `full` (5.48 ms).

For production direct SCF the comparison that matters is different. There,
Auto goes through the block kernels, and an explicit engine does not: the
memory-direct build is several times faster with Auto than with explicit HGP
(§9). Choose explicit engines for cross-checks, not for speed.

### Implementation Files

| File | Role |
|---|---|
| `src/integrals/hgp.h` | Public API: `_contracted_eri_elem`, `_compute_2e`, `_compute_2e_fock`, `_compute_2e_fock_uhf` |
| `src/integrals/hgp.cpp` | Primitive VRR (`hgp_vrr`, contracted via `hgp_contract_a0c0`), HRR passes (`hgp_hrr_ab`, `hgp_hrr_cd`, `hgp_hrr_finalize`), reusable `EriScratch` (`vrr`, `hrr`, and contracted `a0c0_accum` buffers), Schwarz table, Fock builders. `_contracted_eri_elem` accumulates per-primitive-pair VRR results directly into `a0c0_accum` and runs `hgp_hrr_finalize` once per shell quartet, matching the HRR-outside-the-primitive-loop algorithm described above. |
| `src/symmetry/hgp_symm.h` | Public API: `_build_skeleton_eri_symm`, `_compute_2e_fock_symm`, `_compute_2e_fock_uhf_symm`, plus spherical-basis variants |
| `src/symmetry/hgp_symm.cpp` | Petite-list contracted-ERI walk, skeleton-Fock symmetrization, signed AO orbits |

### Reference

T. Head-Gordon and J. A. Pople, *A method for two-electron Gaussian integral
and integral derivative evaluation using recurrence relations*, J. Chem. Phys.
**89**, 5777 (1988). The factorization argument and the HRR-outside-contraction
identity are due to that paper.

---

## 13. MP2 Correlation Energy

### Second-Order Perturbation Theory

Møller-Plesset perturbation theory partitions the Hamiltonian as
\(\hat H = \hat F + \hat V'\), where \(\hat F = \sum_i \hat f_i\) is the Fock
operator and \(\hat V'\) is the fluctuation potential. The second-order energy
correction is:

\[
E^{(2)} = \sum_{ijab} \frac{|\langle ij || ab \rangle|^2}{\varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b}
\]

where \(i, j\) label occupied and \(a, b\) label virtual orbitals, and
\(\langle ij || ab \rangle\) are antisymmetrized two-electron integrals in the
MO basis.

### RMP2 (Closed-Shell)

For RHF reference, using spatial orbitals and factoring out spin:

\[
E_{RMP2} = \sum_{i,j}^{occ} \sum_{a,b}^{virt}
\frac{(ia|jb)\left[2(ia|jb) - (ib|ja)\right]}
{\varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b}
\]

(In code, `src/post_hf/mp2_rmp2.cpp` loops over unique occupied pairs \(i \le j\)
with symmetry factor \(1\) for \(i = j\) and \(2\) for \(i < j\), and over all
\(a, b\).)

where \((ia|jb)\) are MO-basis ERIs obtained by the AO→MO four-index
transformation:

\[
(ia|jb) = \sum_{\mu\nu\lambda\sigma} C_{\mu i} C_{\nu a} (\mu\nu|\lambda\sigma) C_{\lambda j} C_{\sigma b}
\]

Performing this contraction as written would cost \(O(n^8)\). The standard trick
is to transform one index at a time — a sequence of quarter-transformations
(AO→MO in the bra pair, then AO→MO in the ket pair) — so that each step is a
matrix multiplication over a single index and the overall cost drops to
\(O(n^5)\).

### UMP2 (Open-Shell)

For UHF reference, same-spin (SS) and opposite-spin (OS) channels are computed
separately:

\[
E_{UMP2}^{SS} = \frac{1}{4}\sum_{ijab}
\frac{|\langle ij||ab\rangle_{\alpha\alpha}|^2 + |\langle ij||ab\rangle_{\beta\beta}|^2}
{\varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b}
\]

\[
E_{UMP2}^{OS} = \sum_{i^\alpha j^\beta a^\alpha b^\beta}
\frac{|\langle i^\alpha j^\beta|a^\alpha b^\beta\rangle|^2}
{\varepsilon_{i^\alpha} + \varepsilon_{j^\beta} - \varepsilon_{a^\alpha} - \varepsilon_{b^\beta}}
\]

The same-spin channels use antisymmetrized integrals (only \(\alpha\alpha\) and
\(\beta\beta\) excitations contribute), while the opposite-spin channel sums over
mixed \(\alpha\beta\) excitations with the bare Coulomb integral. The total
correlation energy is \(E_{UMP2} = E_{UMP2}^{SS} + E_{UMP2}^{OS}\); reporting the
two contributions separately is useful because spin-component-scaled variants
(SCS-MP2) reweight them independently.

### Resolution-of-the-Identity MP2 (RI-MP2 / DF-MP2)

The bottleneck in conventional MP2 is not the final denominator formula, but
the need to form or contract four-index electron-repulsion integrals in the MO
basis. Resolution-of-the-identity (RI), also called density fitting (DF),
avoids this by expanding products of two AO basis functions in an **auxiliary
basis** \(\{P,Q,\dots\}\):

\[
\phi_\mu(\mathbf r)\phi_\nu(\mathbf r)
\approx \sum_P C_{\mu\nu}^{P}\,\chi_P(\mathbf r)
\]

The fitting coefficients are chosen in the Coulomb metric. Define the
two-center auxiliary metric and the three-center Coulomb tensor

\[
J_{PQ} = (P|Q)
\]

\[
B_{\mu\nu}^{P} = (\mu\nu|P)
\]

where

\[
(\mu\nu|P) =
\iint \phi_\mu(\mathbf r_1)\phi_\nu(\mathbf r_1)
\frac{1}{r_{12}}
\chi_P(\mathbf r_2)\,d\mathbf r_1\,d\mathbf r_2
\]

Then the four-center AO ERI is approximated as

\[
(\mu\nu|\lambda\sigma)
\approx
\sum_{PQ}
(\mu\nu|P)\,(J^{-1})_{PQ}\,(Q|\lambda\sigma)
\]

This is the central RI factorization: instead of one rank-4 object, the
problem is split into a rank-2 auxiliary metric and rank-3 three-center
integrals.

#### Metric factorization

In practice one does not form \(J^{-1}\) explicitly. Instead, factorize the
positive-semidefinite metric as either

\[
\mathbf J = \mathbf L \mathbf L^T
\]

via Cholesky, or

\[
\mathbf J = \mathbf U \boldsymbol\Lambda \mathbf U^T
\]

via eigendecomposition when linear dependencies are present. The working fitted
pair factors are then built as

\[
\widetilde B_{\mu\nu}^{Q}
=
\sum_P (\mu\nu|P)\,X_{PQ}
\]

with \(X = L^{-T}\) in the Cholesky case or
\(X = U \Lambda^{-1/2}\) after discarding tiny eigenmodes in the eigen fallback.
This is numerically safer than constructing \(J^{-1}\) by itself.

#### RI-MP2 in the MO basis

Once the fitted AO-pair factors \(\widetilde B_{\mu\nu}^{Q}\) are available,
the occupied-virtual MO factors are

\[
\widetilde B_{ia}^{Q}
=
\sum_{\mu\nu} C_{\mu i} C_{\nu a}\,\widetilde B_{\mu\nu}^{Q}
\]

and the four-index MO ERI is approximated by a Gram product:

\[
(ia|jb) \approx \sum_Q \widetilde B_{ia}^{Q}\widetilde B_{jb}^{Q}
\]

So the MP2 energy uses the same formulas as conventional MP2, but with these
fitted \((ia|jb)\) values. The asymptotic cost drops because the expensive
four-index AO tensor is never built; storage moves from \(O(N^4)\) toward
\(O(N^2 N_{\text{aux}})\).

#### Closed-shell and open-shell views

For RHF references, RI-RMP2 simply replaces each transformed \((ia|jb)\) in the
usual RMP2 expression by its auxiliary-space Gram form. For UHF references, the
same idea is applied separately to the \(\alpha\alpha\), \(\beta\beta\), and
\(\alpha\beta\) channels:

\[
(i^\alpha a^\alpha|j^\alpha b^\alpha)
\approx \sum_Q \widetilde B_{i^\alpha a^\alpha}^{Q}\widetilde B_{j^\alpha b^\alpha}^{Q}
\]

\[
(i^\beta a^\beta|j^\beta b^\beta)
\approx \sum_Q \widetilde B_{i^\beta a^\beta}^{Q}\widetilde B_{j^\beta b^\beta}^{Q}
\]

\[
(i^\alpha a^\alpha|j^\beta b^\beta)
\approx \sum_Q \widetilde B_{i^\alpha a^\alpha}^{Q}\widetilde B_{j^\beta b^\beta}^{Q}
\]

The same-spin / opposite-spin decomposition of UMP2 is unchanged; RI only
changes how the underlying two-electron quantities are assembled.

#### What Planck builds natively

Planck's RI-MP2 path constructs:

1. the auxiliary basis \(\{\chi_P\}\),
2. the two-center metric \((P|Q)\),
3. the packed three-center tensor \((\mu\nu|P)\),
4. a metric factorization with linear-dependence filtering,
5. fitted occupied-virtual factors \(\widetilde B_{ia}^{Q}\),
6. and finally the conventional MP2 energy expressions using the fitted
   \(ovov\) blocks.

So the theory-to-code map is:

\[
(\mu\nu|P),\ (P|Q)
\;\longrightarrow\;
\widetilde B_{\mu\nu}^{Q}
\;\longrightarrow\;
\widetilde B_{ia}^{Q}
\;\longrightarrow\;
(ia|jb)_{\text{RI}}
\;\longrightarrow\;
E_{MP2}
\]

Everything is enabled by the `mp2_use_ri` keyword, with the auxiliary basis
named by `mp2_ri_basis`. Implementation: `src/post_hf/ri/ri_eri.cpp`, with the
auxiliary-basis loader in `src/basis/rifit.cpp`.

Two details of the cache matter. First, steps 1–4 and the pair factors
\(\widetilde B_{\mu\nu}^{Q}\) are built once per geometry
(`ensure_ri_3c_ready`) and shared by every RI consumer, RI-MP2 and RI-JK alike;
one cache key (geometry, orbital basis, auxiliary basis, and `basis_type`)
invalidates all of them when any of those inputs change
(`ri_invalidate_if_key_changed`). Second, the auxiliary functions follow
`basis_type`: a spherical orbital basis is fitted with spherical auxiliary
functions, as in PySCF and every other code, because the published fitting
sets were optimized as spherical sets. Fitting a spherical basis with Cartesian
auxiliaries is not wrong, but it adds 14–20 % more functions and moves the
energy by an amount of the order of the fitting error itself, which makes
results incomparable with other codes (`docs/RI_SPHERICAL_AUX.md`).

### RI Beyond MP2: the JK Builder, CASSCF, and FCI

Nothing in the RI factorization is specific to MP2. Once the fitted pair factors
\(\widetilde B_{\mu\nu}^{Q}\) exist, *any* consumer of a four-center ERI can be
re-expressed in terms of them. Planck exploits this in three further places,
and the stability analysis of an RI-JK SCF reads its MO integrals the same way
(`transform_eri_ri`).

#### The RI-JK Fock builder

The Coulomb and exchange matrices are contractions of the ERI tensor against the
density, so both factor through the fitted three-index quantities. For Coulomb,
contract the density into an auxiliary-space vector first:

\[
d_Q = \sum_{\lambda\sigma} \widetilde B_{\lambda\sigma}^{Q} P_{\lambda\sigma}
\qquad\Longrightarrow\qquad
J_{\mu\nu} = \sum_Q \widetilde B_{\mu\nu}^{Q}\, d_Q
\]

This is two \(O(N^2 N_{\text{aux}})\) passes; the \(N^4\) tensor never appears.
Exchange needs the density factorized into occupied orbitals rather than
contracted away, because its index pattern entangles the bra and ket:

\[
K_{\mu\nu} = \sum_{Q}\sum_{i} \widetilde B_{\mu i}^{Q}\, \widetilde B_{\nu i}^{Q},
\qquad
\widetilde B_{\mu i}^{Q} = \sum_{\lambda} C_{\lambda i}\, \widetilde B_{\mu\lambda}^{Q}
\]

so \(K\) costs a half-transform into the occupied space followed by a Gram
product. This is the standard reason RI helps Coulomb more than exchange.

Planck's `build_ri_k` gets the occupied-space cost without assuming the
density is an SCF density. It factors whatever density it is given,
\(\mathbf P = \mathbf X \mathbf s \mathbf X^{\mathsf T}\) over the eigenvalues
above \(10^{-12}\), and builds
\(K = \sum_Q (\widetilde B^Q \mathbf X)\, \mathbf s\, (\widetilde B^Q \mathbf X)^{\mathsf T}\).
An SCF density has rank \(n_{\text{occ}}\), so this costs \(N^2 n_{\text{occ}}\)
per auxiliary function; SAD guesses, CASSCF densities and the non-idempotent
trial densities of a response calculation stay exact, with whatever rank
they have ("B2" in `docs/ERI_FOCK_BLAS_SCOPE.md`). Those products are large
GEMMs, and with `PLANCK_EIGEN_BLAS` (the default) Eigen hands them to the
system BLAS: 1.6× on a benzene / cc-pVTZ RI-JK SCF on Accelerate ("B1").
Functions: `build_ri_j`, `build_ri_k`, and the assembled `build_ri_fock_rhf` /
`build_ri_fock_uhf`.

The `scf_ri_jk` keyword puts this builder in place of the exact Fock build,
in the HF loops and in the Kohn-Sham assembly of `planck-dft` (pure, global
and range-separated hybrid functionals). Everything that differentiates or
linearizes that SCF then has to use the same fitted operator, or it describes
a different energy: SOSCF and stability reach it through
`SCF::two_electron_fock`, the one place the fitted/exact choice is made, and
the SCF gradient's two-electron term comes from
`build_ri_scf_two_electron_gradient`, which is the RI gradient of the next
subsection applied to the SCF's own two-particle density.

#### Range-separated exchange under RI: one fit per kernel

A range-separated hybrid needs exchange with an attenuated kernel,
\(\operatorname{erf}(\omega r)/r\) or its complement. Density fitting the
attenuated integrals with the *Coulomb* metric would be the wrong
approximation. Each kernel is fitted in its own metric instead,
\((\mu\nu|P)_\omega\,\mathbf V_\omega^{-1/2}\), which is what PySCF does
(`DF.range_coulomb`). The attenuated 3c and 2c integrals reuse the Coulomb
recurrence with \(\rho \to \lambda\rho\), \(\lambda = \omega^2/(\omega^2+\rho)\),
and a \(\sqrt\lambda\) on the seed.

Which fits exist depends on the functional, and the choice changes the RI
energy (each fit has its own error). Writing Planck's exchange as
\(c_{fr}K[1/r] + c_{sr}K[\operatorname{erfc}]\), `RI::ri_exchange_terms` picks:
\(c_{fr}K[1/r]\) for a global hybrid, \(c_{sr}K[\operatorname{erfc}]\) alone for
HSE, \(c_{fr}K[\operatorname{erf}]\) alone for a long-range-corrected functional,
and \((c_{fr}+c_{sr})K[1/r] - c_{sr}K[\operatorname{erf}]\) for CAM-type
functionals. The Fock build, the gradient and the KS orbital Hessian all read
this one list, so they cannot disagree about which fits exist. The gradient
differentiates each term in its own fit, with its own \(\mathbf V_\omega^{-1}\)
and its own attenuated derivative integrals.

One gate taught a lesson about references. Planck's CAM-B3LYP RI gradient
sat \(3\times10^{-9}\) Ha/Bohr from PySCF's, while HSE06 agreed to
\(3\times10^{-11}\). The two codes' exact-integral CAM gradients agree to
\(10^{-10}\), so the gap was in the erf fit. A Richardson finite difference of
Planck's own RI energy matched Planck's analytic gradient to
\(4\times10^{-10}\), and PySCF's sat \(3\times10^{-9}\) away from it. The erf
metric is badly conditioned, and the reference's DF gradient does not quite
differentiate its own energy there. When an analytic gradient disagrees with a
reference, a finite difference of the program's *own* energy decides which of
the two is wrong.

#### The RI integrals are four-center integrals

A three-center integral is a four-center one with a constant function on the
fourth center: \((ab|c) = (ab|c\,1)\). The constant is an s Gaussian with
exponent 0 and coefficient 1 placed on the auxiliary center. The primitive pair
\((c, 1)\) then has total exponent \(\zeta = \gamma\), center \(\mathbf Q =
\mathbf C\) and prefactor \((\pi/\gamma)^{3/2}\), and the four-center seed
\(2\pi^{5/2}/(\zeta\eta\sqrt{\zeta+\eta})K_{ab}\) reduces exactly to the
three-center one. The metric is likewise \((P|Q) = (P\,1|Q\,1)\).

So Planck computes the RI integrals with the same HGP shell-block kernels as
the four-center Fock build (Section 12). One primitive pass gives every
Cartesian component of a shell block, the HRR runs once per contracted block,
and four primitive triples share the SIMD lanes. The derivative kernel gives
the A, B and C derivatives from one recurrence at \(L+1\), and the unit leg's
derivative is zero. The earlier per-component code reran the full recurrence
for every component of every AO-function pair: a (d d|f) triple did roughly
\(6\times6\times10 = 360\) times the necessary work. The benzene RI-JK gradient
went from 7.8 s to 0.8 s (`docs/RI_KERNEL_PERFORMANCE.md`).

That speedup moved the bottleneck, which is the usual lesson. After the
kernels, a profile showed three of four threads idle at a barrier while
serial loops ran: unpacking the fitted factors, the RI-J products, the metric
solves, and dense Cartesian-to-spherical transforms that multiplied
block-diagonal matrices as if they were full. None of those were "the
integrals", and none would have shown up before the integrals got fast.

#### RI-routed CASSCF and FCI

Both CASSCF and FCI need the ERIs transformed into the active MO space. That
transform is just a four-index contraction against \(\mathbf C\), so it too can
run off the fitted factors: transform each three-index factor into the MO legs
and take the Gram product, instead of building the AO ERI tensor and
transforming it. The seam is `transform_eri_ri` in `src/post_hf/integrals.cpp`,
which the active-space transform routes through whenever `mp2_use_ri` is set.
The CI engine downstream is unchanged — it consumes an MO integral list and
neither knows nor cares that the list was fitted.

Both are gated against PySCF's own density-fitted CASSCF and FCI (not its
conventional ones) to \(\sim10^{-9}\) Eh. That is the correct comparison: a
fitted calculation should reproduce a *fitted* reference exactly, and would
differ from a conventional one by the fitting error, which is a property of the
auxiliary basis, not a bug.

#### The RI gradient, and the term with no dense analog

The subtle part is the gradient. It is not enough to compute an RI energy and
then differentiate it with the dense gradient code — that would be
differentiating one function while evaluating the derivative of another. To be
a true derivative of the RI energy, every term that differentiates a *fitted*
quantity must itself be fitted: the derivative integrals and the two-particle
density of the fitted correlation energy. Terms that differentiate the SCF
follow the SCF, which is exact unless RI-JK is on (see the orbital response
below).

Differentiating the fitted ERI \((\mu\nu|\lambda\sigma) = \mathbf J \mathbf
V^{-1} \mathbf J^{T}\) by the product rule gives two terms, because the metric
\(\mathbf V\) is itself geometry-dependent:

\[
\frac{\partial E_2}{\partial R}
=
\underbrace{\sum_{(\mu\nu),P} w\,\Gamma^3_{(\mu\nu),P}\,
\frac{\partial J_{(\mu\nu),P}}{\partial R}}_{\text{3-center derivative}}
\;-\;
\underbrace{\tfrac{1}{2}\sum_{PQ}\gamma_{PQ}\,
\frac{\partial V_{PQ}}{\partial R}}_{\text{metric derivative}}
\]

The second term **has no counterpart in the dense four-center gradient**. It
exists purely because RI factors through \(\mathbf V\), and dropping it — an
easy and tempting mistake, since it looks like a fitting detail rather than
physics — leaves a gradient that is not the derivative of anything. Note also
that both terms couple through \(\mathbf V^{-1}\), not \(\mathbf V^{-1/2}\):
the symmetric half-metric is a convenience for building the *energy*'s Gram
form, but the gradient sees the full inverse.

\(\Gamma^3\) is the fitted three-index two-particle density, the RI analog of
the dense \(n_{ao}^4\) pair density:

\[
\Gamma^3_{(ia),Q} = \sum_{jb} D_{(ia),(jb)}\, \widetilde B_{(jb),Q}
\]

which stays in the \(N^2 N_{\text{aux}}\) working set. Planck never forms the
AO pair density to get there: each amplitude block is kept factored as
\(C_o\,\tilde t\,C_v\) on both legs, the ket legs are contracted with the
auxiliary factor first, and one GEMM over the amplitudes gives the
occupied-virtual intermediate (`RI::PairDensityBlock`). An RI-MP2 gradient on
benzene/6-31G\* with a direct SCF peaks at 332 MiB this way, against 2.1 GiB
when the \(N^4\) AO pair density was built and then fitted. The orbital-response
half (§15) is *not* fitted: the Lagrangian `imat` is built by `build_ri_imat_from_pair_blocks`
through an \(N^2 N_{\text{aux}}\) intermediate rather than an \(N^4\) ERI,
because it differentiates the fitted correlation energy, but the CPHF orbital
Hessian and the relaxed density's \(V_{\text{eff}}\) differentiate the SCF,
which is exact. Planck once fitted those too ("every stage fitted"), and the
gradient then missed its own energy finite difference by
\(\sim4\times10^{-6}\) Ha/Bohr on water 6-31G*/cc-pVDZ-RIFIT; with the
exact operator it is \(1.3\times10^{-7}\), the dense-MP2 floor. The rule:
each term uses the operator of the energy it differentiates. Both response
terms go through `SCF::two_electron_fock`, which is fitted only when the SCF
itself ran RI-JK (`docs/RI_MP2_GRADIENT_RESPONSE.md`).

The payoff is that RI-MP2 gradients and geometry optimizations are available for
both RHF and UHF references, in Cartesian and spherical bases, and RI-MP2
frequencies are gated against a PySCF Hessian built from finite differences
of its RI-MP2 energy.

The derivative integrals are never stored. A stored
\(\partial J/\partial R\) is \(3 N_{\text{atoms}}\) matrices of
\(N^2 N_{\text{aux}}\), about 32 GB for 20 atoms at \(N = 300\) with a JKFIT set; instead
`build_ri_two_electron_gradient` contracts each derivative element the moment
it is computed (`for_each_3c_deriv`, `for_each_2c_deriv`). Those loops run in
parallel over auxiliary shells, and each shell accumulates into its own
\(N_{\text{atoms}}\times 3\) partial, summed in shell order, so the gradient is
identical at any thread count (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`, G6).

Functions: `build_ri_two_electron_gradient`, `build_ri_scf_two_electron_gradient`,
`build_ri_gamma3_ov`, `build_ri_gamma3_from_pair_blocks`, `build_ri_imat_from_pair_blocks`, all in
`src/post_hf/ri/ri_eri.cpp`; `compute_3c_eri_deriv` / `compute_2c_eri_deriv`
store the derivative tensors for the unit tests.

### RMP2 Natural Orbitals

Once the correlation energy is in hand, the unrelaxed RMP2 one-particle density matrix can be diagonalized to produce **natural orbitals** (NOs) and their occupation numbers. The unrelaxed density is block-diagonal in the canonical MO basis:

\[
\gamma^{MP2}_{pq} = \begin{cases}
2\delta_{ij} + P^{occ}_{ij} + P^{occ}_{ji} & p,q \in \text{occupied} \\
P^{virt}_{ab} + P^{virt}_{ba} & p,q \in \text{virtual} \\
0 & \text{otherwise (unrelaxed)}
\end{cases}
\]

where \(P^{occ}\) and \(P^{virt}\) are the occupied-occupied and virtual-virtual MP2 density corrections. The "unrelaxed" qualifier means the occupied-virtual block (which would require solving the coupled-perturbed HF equations, see [§15](#15-coupled-perturbed-hf-and-the-mp2-gradient)) is set to zero — this density gives natural orbitals cheaply but is not the fully relaxed density used for properties like the dipole.

Diagonalizing the symmetrized density (a real symmetric eigenproblem) gives eigenvalues sorted in descending order and eigenvectors \(\mathbf U\) that define the canonical-MO → natural-orbital rotation. The AO-basis natural-orbital coefficients follow by left-multiplying with the HF MO coefficient matrix:

\[
\mathbf C^{NO}_{AO} = \mathbf C^{HF}_{AO} \cdot \mathbf U^{MO \to NO}
\]

The eigenvalues are the natural-orbital occupation numbers. Values near 2 indicate strongly occupied, HF-like orbitals; values of roughly 0.01–0.1 mark correlation-driven occupation of nominally virtual orbitals. Because those fractionally occupied NOs are exactly the orbitals where a single determinant is inadequate, the occupation spectrum is a practical guide for selecting an active space for a subsequent CASSCF calculation.

---

## 14. Analytic Nuclear Gradients

### Hellmann-Feynman Theorem and Pulay Forces

For a variational wavefunction, the nuclear gradient has the
Hellmann-Feynman form only when the basis is complete. For finite atom-centered
Gaussian basis sets, the basis functions move with the nuclei, introducing
**Pulay forces** — additional terms arising from the nuclear-coordinate
dependence of the basis.

The full RHF energy gradient with respect to nuclear coordinate \(X_A\) is:

\[
\frac{dE}{dX_A} =
\sum_{\mu\nu} P_{\mu\nu} \frac{\partial H^{core}_{\mu\nu}}{\partial X_A}
+ \frac{1}{4}\sum_{\mu\nu\lambda\sigma} \Gamma_{\mu\nu\lambda\sigma}
\frac{\partial(\mu\nu|\lambda\sigma)}{\partial X_A}
- \sum_{\mu\nu} W_{\mu\nu} \frac{\partial S_{\mu\nu}}{\partial X_A}
+ \frac{\partial E_{nuc}}{\partial X_A}
\]

where:

- \(P_{\mu\nu} = 2\sum_{i}^{occ} C_{\mu i} C_{\nu i}\) is the total one-particle density matrix
- \(\Gamma_{\mu\nu\lambda\sigma} = 2P_{\mu\nu}P_{\lambda\sigma} - P_{\mu\lambda}P_{\nu\sigma}\) is the two-particle density for RHF (hence the \(\tfrac{1}{4}\) prefactor, matching `0.25 * gamma` in `src/gradient/two_electron_gradient.h`)
- \(W_{\mu\nu} = 2\sum_{i}^{occ} \varepsilon_i C_{\mu i} C_{\nu i}\) is the
  **energy-weighted density matrix** (the Pulay term coefficient). The
  \(\varepsilon_i\) must be eigenvalues of the true converged Fock, not of a
  DIIS-extrapolated one (§7).

### Derivative Integrals

The derivative of the overlap integral with respect to center \(\mathbf A\):

\[
\frac{\partial S_{\mu\nu}}{\partial A_x}
= l_{Ax}\, S(l_{Ax}-1, l_{Bx}; \ldots) - 2\alpha\, S(l_{Ax}+1, l_{Bx}; \ldots)
\]

by the Gaussian angular-momentum shift rule. Similarly for kinetic, nuclear
attraction, and ERI derivative integrals. The one-electron derivatives are
`_compute_1e_deriv_A`, `_compute_nuclear_deriv_A_elem` and
`_compute_nuclear_deriv_C_xyz` in `os.cpp`.

**The one-electron terms, once.** Every gradient that has a one-electron
part (RHF, RKS, UHF, ROHF, UKS, RMP2, UMP2, the double-hybrid Eq. 33 term)
calls `one_electron_gradient(calc, ao_pairs, D, W)` in `gradient.cpp`. It
returns five \(N_{atoms}\times 3\) pieces (`OneElectronGradient` in
`src/gradient/gradient.h`): the kinetic and basis-function nuclear-attraction
parts of \(\sum D\,\partial h/\partial R\), the nucleus-position part, the ECP
core-potential derivative (`ecp`), and \(\sum W\,\partial S/\partial R\). Each caller
keeps the pieces it needs: an SCF gradient takes `total()`
(\(h\) minus \(S\)), the MP2 and DH paths take `core()` and build their own
overlap term. Because \(h\) and \(S\) are symmetric, only the symmetric parts
of \(D\) and \(W\) contribute, so the function symmetrizes them and walks
each unordered AO pair once. Pair \((i,j)\) gets weight \(2D_{ij}\), plus the
bra derivative of \((j,i)\) on \(j\)'s atom when \(i \ne j\).

Two things made this term cheaper (G5 in
`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`). The nucleus-position
derivative \(\partial V^C_{\mu\nu}/\partial C\) used to run the whole nuclear
VRR once per axis. The Boys values and the \(V\) recurrence do not depend on
the axis, so `_compute_nuclear_deriv_C_xyz` builds them once and runs only
the derivative recurrence and HRR per axis. The loop is also threaded over
AO pairs in 64 fixed bins, the same determinism rule as the 2e loop below.
Before this, six copies of the block existed, and two of them (MP2's and the
DH contraction) did several times the necessary work. The term had been
priced at 14–32 % of an RHF gradient call before anything was built, and
the measured gain matched that: 8 H2O / 6-31G 0.87 → 0.78 s for the whole
run. The ERI derivative
\(\partial(\mu\nu|\lambda\sigma)/\partial \mathbf X\) for the four centres
(12 numbers) goes through `compute_eri_deriv_dispatch`, which sends
`engine auto` and `engine hgp` to HGP and everything else to OS. Rys has no
per-component derivative.

The ERI derivative is 98 % of an SCF gradient, so how the loop runs matters
more than anything else in this section.

**One loop, every reference.** RHF, RKS, UHF, ROHF, UKS and the RMP2/UMP2
gradients all go through `two_electron_gradient`
(`src/gradient/two_electron_gradient.h`) with their own \(\Gamma\); only the
two-particle density differs between them (§15 shows why the MP2 densities
fit).

**Permutations only change \(\Gamma\).** A quartet \((ij|kl)\) appears eight
ways in \(\sum \Gamma\,\partial(ij|kl)\). Swapping \(i\leftrightarrow j\),
\(k\leftrightarrow l\) or bra and ket does not change which atom each centre's
derivative belongs to: the derivative with respect to the centre of \(k\) is
the same number whether \(k\) sits in the bra or the ket. So the loop visits
each unordered pair of AO pairs once (\(q \ge p\)), sums \(\Gamma\) over the
swaps, and applies a single \(\partial(ij|kl)\). This is exact for any
\(\Gamma\), symmetric or not, and it skips the derivative integral entirely
when the summed \(\Gamma\) is zero.

**Threads and determinism.** Bra pairs are dealt into 64 fixed bins
(\(p \bmod 64\)), each bin with its own \(N_{atoms}\times 3\) partial, summed
in bin order at the end. The bin a pair lands in does not depend on the
thread count, so neither does the gradient, to the last bit. This is the
same rule as the Fock build and the FCI sigma build: fix the partition of work
into accumulators, not just the order they are summed.

On 4 H2O / 6-31G\* at four threads this loop takes the RHF gradient from
56.4 s (square loop, OS, one core in practice) to 3.42 s.

**Shell-quartet derivative kernels.** The per-component derivative (still
used by explicit engines) evaluates up to 24 contracted ERIs for each AO
quartet, each
with its own primitive loop. The block kernels compute every component of a
shell quartet from one primitive pass:

- `HgpDerivBlockKernel` (`hgp_deriv_block_eri.h`): one VRR to
  \((L_A+L_B+1 \mid L_C+L_D+1)\), contracted four ways (weights \(1\),
  \(2\alpha\), \(2\beta\), \(2\gamma\)), then the energy kernel's HRR
  (`hgp_block::hrr`) on each raised and lowered shell quartet. Contracting
  before the HRR is why HGP wins on contracted shells.
- `RysDerivBlockKernel` (`rys_deriv_block_eri.h`): libcint's route. A
  component is \(\sum_r w_r I_x I_y I_z\), and differentiating along axis
  \(q\) touches only \(I_q\):
  \(\partial_{A_q} I_q(a) = 2\alpha I_q(a+1) - a\, I_q(a-1)\). The axis
  tables are built one step higher on A, B and C, and each derivative is one
  root dot product with the differentiated axis swapped in. The exponent is
  known per primitive quartet, so no extra contraction is needed.

Both take \(\mathbf D = -(\mathbf A + \mathbf B + \mathbf C)\) from
translational invariance: moving all four centres together leaves the
integral unchanged. Both apply the component norm of the *unraised*
function, because the derivative raises the bare angular factor, not the
normalized function.

They are gated in `planck-eri-derivative-kernels` against per-component OS for
every component and all 12 derivatives (D included, which OS computes
explicitly) on water in 6-31G, 6-31G\*, cc-pVDZ and cc-pVTZ. Agreement is
\(\le 6\times10^{-15}\) relative through cc-pVDZ. On cc-pVTZ the two
per-component engines OS and HGP themselves differ by \(5.4\times10^{-13}\),
and the block kernels sit inside that spread (Rys2D \(1.0\times10^{-13}\),
HGP \(1.8\times10^{-13}\) relative to OS).

Under `engine auto` the gradient loop walks shell quartets
(`accumulate_block_eri_gradient`) and visits exactly the AO quartets the AO
loop did, with the same \(\Gamma\) folding and bins. Each block's derivatives
come from `auto_deriv_kernel()`: Rys2D for one-primitive blocks at
\(L \ge 4\) and three-quartet blocks at \(L \ge 7\), HGP for the rest, the
same split as the energy build. That split was measured for derivatives
rather than assumed, and it beat both HGP-only and Rys2D-everywhere. On 4 H2O
/ 6-31G\* the whole gradient run falls from 4.75 s to 1.21 s at four threads.
Explicit engines keep the AO loop, so `--engines os,auto` comparisons test the
kernels against an independent path.

### UHF Gradient

The UHF gradient has the same structure but uses the total density
\(P^T = P^\alpha + P^\beta\) for the Coulomb part and separate \(P^\alpha\),
\(P^\beta\) for the spin-specific exchange. The energy-weighted density is:

\[
W_{\mu\nu} = \sum_{i}^{\alpha,occ} \varepsilon^\alpha_i C^\alpha_{\mu i} C^\alpha_{\nu i}
           + \sum_{i}^{\beta,occ}  \varepsilon^\beta_i  C^\beta_{\mu i}  C^\beta_{\nu i}
\]

### ROHF Gradient

The ROHF gradient is *structurally* identical to the UHF gradient — the same
Hellmann-Feynman + Pulay terms, contracted over the alpha/beta densities
\(P^\alpha, P^\beta\) that ROHF supplies just like UHF. Only the
energy-weighted density changes, and that change is instructive.

The forms above, \(W = \sum_i \varepsilon_i C_i C_i^{\mathsf T}\), are only
valid because the orbitals **diagonalize the Fock matrix whose eigenvalues
appear in the sum** — true for RHF and UHF, where \(C^{\mathsf T} F C\) is
diagonal. ROHF orbitals do *not* have this property: they diagonalize the
effective *Roothaan* Fock, so \(C^{\mathsf T} F^\alpha C\) and
\(C^{\mathsf T} F^\beta C\) carry non-zero closed–open and open–virtual
off-diagonal blocks. Dropping those blocks (which the naive \(\sum_i \varepsilon_i\)
form silently does) gives the wrong Pulay term.

The correct ROHF energy-weighted density is built directly in the AO basis from
the two spin densities and the two converged spin Fock matrices:

\[
W = P^\alpha F^\alpha P^\alpha + P^\beta F^\beta P^\beta
\]

This is exactly PySCF's ROHF `make_rdm1e` (\(W_a + W_b\)), and it reduces to the
RHF/UHF forms above in the closed-shell and unrestricted limits. All four
matrices are already stored by the ROHF SCF, so no Fock rebuild is needed at
gradient time. Note that **no CPHF / Z-vector solve is involved** — ROHF SCF is
variational, so its orbital-response gradient term vanishes at the minimum, the
same reason the RHF/UHF *SCF* gradients need no response solve. (A Z-vector
solve re-enters for the ROHF-*MP2* (ROMP2) analytic gradient, which is a
separate, non-variational problem implemented in `compute_romp2_gradient` in
`src/post_hf/mp2_gradient.cpp`.) Implemented in `build_rohf_energy_weighted_density`
and `compute_rohf_gradient` in `src/gradient/gradient.cpp`.

**Spherical basis caveat.** When the AO matrices live in the spherical
(real-solid-harmonic) basis, they are mapped back to the Cartesian basis with a
lift \(M_{\text{cart}} = C^{\mathsf T} M_{\text{sph}} C\) so the Cartesian
derivative-integral engine can be reused. Because that transform \(C\) is
non-square (\(n_{\text{sph}} \times n_{\text{cart}}\), so \(C C^{\mathsf T} \ne
I\)), it does **not** distribute through the triple product:
\(\text{lift}(P F P) \ne \text{lift}(P)\,\text{lift}(F)\,\text{lift}(P)\). \(W\)
must therefore be built in the spherical basis *first* and lifted **once** — the
same one-shot lift the RHF/UHF paths apply to their MO-built \(W\). Building it
from separately-lifted factors is a subtle, silent error that only shows up on
shells with \(L \ge 2\) (where the Cartesian and spherical function counts
differ).

### Analytic Kohn-Sham DFT Gradients

For Kohn-Sham DFT, the variational part of the gradient has the same
Hellmann-Feynman + Pulay structure as HF, but the effective one-electron
operator is now the KS operator and the total energy contains the semilocal
exchange-correlation term:

\[
E_{KS}
= E_{1e} + E_J + c_x E_x^{HF} + E_{xc}^{sl} + E_{nuc}
\]

Here \(c_x\) is the global-hybrid exact-exchange fraction
(\(c_x = 0\) for pure LDA/GGA, \(c_x > 0\) for B3LYP/PBE0), and
\(E_{xc}^{sl}\) denotes the semilocal libxc contribution evaluated on the
numerical grid.

Planck therefore splits the DFT gradient into two conceptually different parts:

1. the **HF-like variational skeleton**, which handles
   \(T\), \(V\), Coulomb, exact exchange, Pulay overlap response, and nuclear
   repulsion;
2. the **XC grid term**, which contributes both an AO-matrix derivative and a
   moving-grid response.

For RKS, the HF-like part is identical to RHF except that the exchange piece in
the two-particle density is scaled by \(c_x\):

\[
\Gamma^{RKS}_{\mu\nu\lambda\sigma}
= 2 P_{\mu\nu} P_{\lambda\sigma}
 - c_x P_{\mu\lambda} P_{\nu\sigma}
\]

For UKS, the Coulomb term still depends on \(P^\alpha + P^\beta\), while exact
exchange remains spin-diagonal and is scaled by the same \(c_x\).

#### XC Derivative Matrix

The key lesson from numerical-grid DFT is that the XC force is **not** best
thought of as one giant scalar derivative of
\(\sum_p w_p \rho_p \varepsilon_{xc,p}\).  Instead, the fixed-grid part is most
cleanly written as a first derivative of the XC potential matrix with respect
to the AO bra coordinate, exactly analogous to the derivative Coulomb and
exchange matrices used in HF gradients.

Planck forms a three-component XC derivative matrix
\(\mathbf V^{xc,(1)}_q\) on the numerical grid and contracts it against the
density block on the atom whose basis functions carry the derivative:

\[
\left(\frac{dE_{xc}}{dX_A}\right)_{\text{fixed grid}}
= 2 \sum_{\mu \in A,\nu} P_{\mu\nu} \, V^{xc,(1)}_{q,\mu\nu}
\]

and similarly for \(Y_A\) and \(Z_A\).  The factor of 2 appears because the
derivative is assembled on the bra AO and the Hermitian ket contribution is
added explicitly, exactly as in the RHF/UHF gradient code.

For an LDA functional, only AO values and first derivatives are needed.  If
\(v_\rho = \partial(\rho \varepsilon_{xc})/\partial \rho\), then for grid point
\(p\),

\[
\widetilde V^{LDA}_{q,\mu\nu}(p)
= w_p \, \partial_q \phi_\mu(\mathbf r_p)\, v_{\rho,p}\, \phi_\nu(\mathbf r_p)
\]

and Planck converts this electron-coordinate derivative into a nuclear
derivative matrix with the sign change
\(\mathbf V^{xc,(1)}_q = -\widetilde{\mathbf V}^{LDA}_q\).

For a GGA functional, the semilocal dependence on
\(\sigma = \nabla \rho \cdot \nabla \rho\) introduces AO gradients and AO
Hessians.  Defining

\[
u_0 = \frac{1}{2} v_\rho,
\qquad
\mathbf u = 2 v_\sigma \nabla \rho
\]

for the RKS case, Planck builds the auxiliary vectors

\[
a_\nu = u_0 \phi_\nu + \mathbf u \cdot \nabla \phi_\nu
\]

\[
b_{q,\mu} = u_0 \, \partial_q \phi_\mu
+ \sum_{r \in \{x,y,z\}} u_r \, \partial_{qr}^2 \phi_\mu
\]

and then accumulates

\[
\widetilde V^{GGA}_{q,\mu\nu}(p)
= w_p\Big[\partial_q \phi_\mu(\mathbf r_p)\, a_\nu
+ b_{q,\mu}\, \phi_\nu(\mathbf r_p)\Big]
\]

again with the nuclear-gradient sign
\(\mathbf V^{xc,(1)}_q = -\widetilde{\mathbf V}^{GGA}_q\).

For UKS, the same construction is carried out separately for the alpha and beta
density matrices.  The gradient-dependent coefficients become spin-coupled:

\[
\mathbf u^\alpha
= 2 v_{\sigma_{aa}} \nabla \rho_\alpha
+ v_{\sigma_{ab}} \nabla \rho_\beta
\]

\[
\mathbf u^\beta
= v_{\sigma_{ab}} \nabla \rho_\alpha
+ 2 v_{\sigma_{bb}} \nabla \rho_\beta
\]

so Planck builds one XC derivative matrix for each spin channel and contracts
them against \(P^\alpha\) and \(P^\beta\) separately.

#### Moving-Grid Response

Atom-centered DFT quadrature adds a second, genuinely DFT-specific force term:
the grid itself moves when the nuclei move.  In Planck’s Treutler-Ahlrichs +
Lebedev + Becke construction, two responses matter:

1. **Becke partition-weight response**:
   the fuzzy-cell partition \(g_A(\mathbf r)\) changes because the interatomic
   shape functions depend on the nuclear coordinates;
2. **owner-point translation response**:
   every atomic grid point translates rigidly with the atom that generated it.

If point \(p\) belongs to atom \(I(p)\), has unpartitioned atomic weight
\(w_p^{atom}\), final Becke weight \(g_{I(p)}(\mathbf r_p)\), and XC energy
density \(f_p = \rho_p \varepsilon_{xc,p}\), then the partition response is

\[
\left(\frac{dE_{xc}}{dX_A}\right)_{\text{weight}}
= \sum_p
 w_p^{atom}
 \times \frac{\partial g_{I(p)}(\mathbf r_p)}{\partial X_A}
 \times f_p
\]

The owner-point translation response is most compactly written in terms of the
same per-point electron-coordinate XC derivative matrix
\(\widetilde{\mathbf V}_q(p)\) used above:

\[
\left(\frac{dE_{xc}}{dX_A}\right)_{\text{point shift}}
= \sum_p \delta_{A,I(p)} \, 2 \sum_{\mu\nu}
\widetilde V_{q,\mu\nu}(p) P_{\nu\mu}
\]

and analogously for \(Y_A\) and \(Z_A\).  This is exactly the extra
“grid-coordinate” force that PySCF labels as the grids response.

Putting everything together,

\[
\frac{dE_{KS}}{dX_A}
= \left(\frac{dE}{dX_A}\right)_{\text{HF-like skeleton}}
+ \left(\frac{dE_{xc}}{dX_A}\right)_{\text{fixed grid}}
+ \left(\frac{dE_{xc}}{dX_A}\right)_{\text{weight}}
+ \left(\frac{dE_{xc}}{dX_A}\right)_{\text{point shift}}
\]

This is why a correct analytic DFT gradient needs more than “HF gradient plus
\(\partial(\rho\varepsilon_{xc})/\partial R\)”: the numerical grid injects its
own geometry dependence.

#### Code Mapping

This subsection is intentionally implementation-specific. The gradient formulas
above are general; the file and function map below explains how Planck
organizes them today.

Planck’s implementation follows the decomposition above:

- `src/dft/base/grid.h` stores the owner atom, unpartitioned atomic weight, and
  Becke partition weight for each molecular-grid point
- `becke_partition_owner_derivatives(...)` in `src/dft/dft_gradient.cpp`
  differentiates the Treutler-adjusted Becke partition
- `compute_xc_nuclear_gradient_rks(...)` and
  `compute_xc_nuclear_gradient_uks(...)` in `src/dft/dft_gradient.cpp` build
  the XC derivative matrices (including meta-GGA \(v_\tau\) terms) and add the
  moving-grid response
- `compute_rks_gradient(...)` / `compute_uks_gradient(...)` in
  `src/gradient/gradient.cpp` provide the HF-like skeleton with Coulomb,
  global-hybrid, and range-separated-hybrid (`ExchangeGradientKernel`) exact
  exchange
- `DFT::Driver::compute_analytic_ks_gradient(...)` in `src/dft/ks_evaluator.cpp`
  sums those pieces into the final \(N_{atoms} \times 3\) gradient, plus VV10
  nonlocal correlation (`compute_vv10_coordinate_gradient`), C-PCM solvation
  (`HartreeFock::Gradient::pcm_gradient`), and D3/D4 dispersion gradients when
  enabled (§22, §23)

---

## 15. Coupled-Perturbed HF and the MP2 Gradient

### RMP2 Z-Vector Method

The RMP2 energy gradient requires the response of the HF density to a nuclear
perturbation. Rather than solving the full CPHF equations for every nuclear
displacement (which would scale as \(O(3N \cdot n_b^3)\)), the Z-vector method
(Handy and Schaefer, 1984) collapses the response into a single solve.

The unrelaxed MP2 one-particle density is:

\[
\tilde P_{\mu\nu} = P^{HF}_{\mu\nu} + D^{MP2}_{\mu\nu}
\]

where \(D^{MP2}\) contains the orbital-response correction from the second-order
amplitudes:

\[
t_{ij}^{ab} = \frac{(ia|jb)}{\varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b}
\]

The relaxed density is obtained from the Z-vector equation:

\[
\sum_{bj} A_{ai,bj} Z_{bj} = L_{ai}
\]

where \(\mathbf A\) is the orbital Hessian (also the CPHF matrix) and
\(\mathbf L\) is the MP2 Lagrangian source term. The final gradient is then
assembled from the relaxed density and the appropriate derivative integrals.

**Solve the system, don't build the matrix.** One linear system needs
\(\mathbf A\) only through its action on a vector:
\(\mathbf A\mathbf x = (\varepsilon_a - \varepsilon_i)\,x_{ai}\) plus the
Coulomb/exchange response of the trial density \(C_v\,x\,C_o^{\mathsf T}\),
which is one Fock build. The UHF solve used to build its
\((n_{ov}^\alpha + n_{ov}^\beta)^2\) matrix one column at a time, one full
direct UHF Fock build per unit column, then factor it. On 2 H2O⁺ / 6-31G\*
that was 541 Fock builds, 59 % of the gradient. `solve_uhf_cphf` now hands
the same operator (now `OrbitalHessian` in `orbital_hessian.cpp`) to the
restarted GMRES the double-hybrid Z-vector already uses
(`DFT::Response::gmres`), preconditioned by the orbital-gap diagonal. It
converges in 16 iterations, or 33 Fock builds, since GMRES spends one action
per iteration on a fresh residual check. The operator is symmetric and
positive definite at a stable minimum, so conjugate gradients would also
work, but a second solver was not worth what it would save. RHF later moved
to the same operator and solver (it used to build \(\mathbf A\) from the full
AO ERI tensor and an \(N^4\) MO transform, even inside a direct SCF), and SOSCF
applies the operator too, so no consumer forms the matrix. On 4 H2O/cc-pVDZ
direct, that made RHF SOSCF 7.1\(\times\) and the RMP2 gradient
1.24\(\times\) faster (`docs/SCF_ORBITAL_HESSIAN_OPERATOR.md`).

The comparison against the dense solution is worth knowing how to read: the
two agree to \(1.2\times10^{-8}\) of \(\max|z|\), and tightening GMRES stops
at about \(5\times10^{-10}\) instead of improving. That floor is the dense
reference's own error, 541 screened direct builds each carrying a little
noise, so the "reference" is not exact either. The printed gradient is the
same either way.

### UMP2 Gradient Intermediates

The UMP2 gradient starts from canonical UHF orbitals and keeps the MP2
correction spin-resolved. A convenient organization is to build three MO
integral blocks:

- \((i^\alpha a^\alpha|j^\alpha b^\alpha)\) for alpha-alpha same-spin pairs
- \((i^\beta a^\beta|j^\beta b^\beta)\) for beta-beta same-spin pairs
- \((i^\alpha a^\alpha|j^\beta b^\beta)\) for alpha-beta opposite-spin pairs

Same-spin terms use antisymmetrized amplitudes,

\[
t^{ab}_{ij,\sigma\sigma} =
\frac{(ia|jb)_\sigma - (ib|ja)_\sigma}
{\varepsilon^\sigma_i + \varepsilon^\sigma_j -
 \varepsilon^\sigma_a - \varepsilon^\sigma_b}
\]

while opposite-spin terms have no exchange contribution,

\[
t^{ab}_{ij,\alpha\beta} =
\frac{(i^\alpha a^\alpha|j^\beta b^\beta)}
{\varepsilon^\alpha_i + \varepsilon^\beta_j -
 \varepsilon^\alpha_a - \varepsilon^\beta_b}.
\]

These amplitudes populate spin-specific occupied/virtual 1-PDM corrections
\(D^\alpha\) and \(D^\beta\), an AO-space spin-summed energy-weighted density
\(W\), and an explicit AO pair-density correction \(\Gamma^{MP2}\). The final
gradient combines those objects with the UHF reference two-particle density
expression and reuses the same derivative-integral contraction infrastructure
as the RHF, UHF, and RMP2 gradients.

### Assembling the MP2 Two-Electron Term

The MP2 gradient's derivative-integral term has two parts: the correlation
pair density (\(2\,\mathrm{dm2buf}\) for RMP2, \(D^\alpha + D^\beta\) for
UMP2) and a separable part that pairs the HF density with the relaxed
density \(\mathbf P^{HF} + 2\mathbf P^{corr}\). The natural way to write it,
following PySCF's `grad/mp2.py`, differentiates only the first function:

\[
g_A = \sum_{p \in A} \sum_{qrs} X_{pqrs}\, \partial_p (pq|rs).
\]

Planck used to evaluate exactly that: a loop over the AO functions on each
atom times \(n_b^3\), one thread, no screening, a fresh per-component
derivative integral per quartet. The SCF gradients use a different loop
(§14) that computes \(\tfrac14 \sum_{pqrs} \Gamma_{pqrs}\, d(pq|rs)/dR_A\)
over all four centres, with every symmetry folded in.

The two agree when \(\Gamma = X\), provided \(X\) symmetrized over
\(r \leftrightarrow s\) has the full 8-fold symmetry of \((pq|rs)\). Each
of the four slots can then be moved to the first position, so the
all-centre sum is four copies of the first-centre sum. Both parts qualify.
The separable part does by inspection. For RMP2 the pair density
\(\sum_{ijab} \tilde T_{ij}^{ab}\,(C_{pi}C_{qa} + C_{qi}C_{pa})\,C_{rb}C_{sj}\),
with \(\tilde T_{ij}^{ab} = 4t_{ij}^{ab} - 2t_{ij}^{ba}\), does because
\(\tilde T\) is symmetric under \((i,a)\leftrightarrow(j,b)\). So
`build_rmp2_gradient_intermediates` and `build_ump2_gradient_intermediates`
now hand their \(\Gamma\) to `two_electron_gradient`
(`src/gradient/two_electron_gradient.h`), the loop the SCF gradients use.
The gradient is identical to the old one in every printed digit, and MP2
gradients get threads, Schwarz screening and the shell-quartet derivative
kernels without any MP2-specific integral code.

Two things in the old code are worth knowing as patterns:

- **A quantity nobody read cost \(O(N^8)\).** The RMP2 builder formed an AO
  pair density over \(\mu\nu\lambda\sigma \times ijab\) and stored it in a
  struct field that no caller used. For 2 H2O / 6-31G\* that one loop was
  essentially the whole 358 s gradient. With it deleted and the sweep moved
  to the shared loop, the run takes 0.65 s.
- **Work inside a loop that does not depend on the loop index.** The UMP2
  sweep rebuilt the separable density \(D^\sigma[p,v,r,s]\) inside its
  \(q\) loop, which \(D^\sigma\) does not depend on, so the same tensor was
  recomputed \(n_b\) times: \(O(n_b^5 n_{occ}^2)\). It is now built once,
  and the Lagrangian \(\mathrm{Imat}_\sigma(q,v) = \tfrac12 \sum_{prs}
  (pq|rs) D^\sigma[p,v,r,s]\) is a separate \(n_b^5\) contraction, threaded
  over \(q\). A 2 H2O⁺ / 6-31G\* UMP2 gradient went from 136 s to 3.5 s,
  and to 0.53 s after the Z-vector and the back-transforms below.

### The T2 → AO Back-Transforms

Both MP2 gradients turn amplitudes into AO four-index densities. Written out
per element, RMP2's pair density is

\[
\mathrm{dm2buf}_{pqrs} = \sum_{ij} \bigl(C_{pi}\,H^{ij}_{qr}
 + C_{qi}\,H^{ij}_{pr}\bigr) C_{sj},
\qquad
H^{ij} = C_v\,\tilde T_{ij}\,C_v^{\mathsf T},
\]

and UMP2's \(D^\alpha\), \(D^\beta\) have the same shape per spin pair with
four index images instead of two. The old loops computed \(H\) with a scalar
\(\sum_{ab}\) per element (\(n_{occ}^2 n_b^2 n_v^2\), serial) and then did
the whole \(\sum_{ij}\) for every output element
(\(n_b^4 n_{occ}^2\)). That was 83 % of the UMP2 gradient once the Z-vector
was fixed.

Three helpers in `mp2_gradient.cpp` now serve both flavours:

- `pair_half_density`: \(H^{ij} = C_l\,T_{ij}\,C_r^{\mathsf T}\), one small
  matrix product per \((i,j)\), threaded over pairs. \(T_{ij}\) is
  \(4T - 2T^{\mathsf T}\) for RMP2, \(\tfrac12(T - T^{\mathsf T})\) for a
  same-spin UMP2 block, and \(T\) itself for \(\alpha\beta\).
- `back_transform_half_density`:
  \(B_{pqrs} = \sum_{ij} C_{pi} H^{ij}_{qr} C'_{sj}\) as two half-transforms,
  each one reshaped matrix product: first over \(j\), then over \(i\). That
  is \(n_b^4 n_{occ}\) work instead of \(n_b^4 n_{occ}^2\).
- `add_symmetrized`: adds the \(p\leftrightarrow q\) (and for UMP2
  \(r\leftrightarrow s\)) images of \(B\) into the output.

One detail removes a whole transform. \(D^\beta\)'s \(\alpha\beta\) term is
\(B_{\alpha\beta}\) read with bra and ket swapped,
\(B_{\alpha\beta}[r,s,p,q]\), so one \(B_{\alpha\beta}\) serves both spins.
The new densities agree with the old loops to \(\le 1.9\times10^{-15}\) of
the tensor's largest element. The gradient is unchanged, the 2 H2O⁺ run went
from 1.83 s to 0.55 s, and RMP2's `dm2buf_full`, serial until then, is now
threaded too.

### MP2 Gradients in a Spherical Basis

Every derivative integral in Planck is Cartesian, but a spherical calculation
keeps its MO coefficients, densities and AO ERI tensor in the
\((2l+1)\)-per-shell working basis. The SCF gradients bridge the two by
lifting each AO matrix once at the point where it meets the derivative kernel
(§14). The MP2 gradient uses the same bridge. It needs a little more care,
because it has more kinds of objects than the SCF gradient.

Let \(\mathbf T\) be the \(n_{sph} \times n_{cart}\) transform, so that
\(\chi^{sph} = \mathbf T \chi^{cart}\). Its rows depend only on \(l\), not on
the geometry, so a derivative passes straight through it:

\[
\frac{\partial}{\partial R}\,(\mathbf T \mathbf X^{cart} \mathbf T^{\mathsf T})
 = \mathbf T \frac{\partial \mathbf X^{cart}}{\partial R} \mathbf T^{\mathsf T}.
\]

For any working-basis matrix \(\mathbf M\) contracted with a derivative,

\[
\operatorname{tr}\!\bigl(\mathbf M\, \partial \mathbf X^{sph}\bigr)
 = \operatorname{tr}\!\bigl(\mathbf T^{\mathsf T}\mathbf M\mathbf T\; \partial \mathbf X^{cart}\bigr),
\]

so lifting \(\mathbf M\) to \(\mathbf T^{\mathsf T}\mathbf M\mathbf T\) is
exact, not an approximation. The MP2 gradient then splits into three kinds of
object:

1. **The Lagrangian stays in the working basis.** The MO coefficients, the
   AO ERI tensor (`ensure_eri` returns the spherical one), the overlap and
   both response solvers are already consistent there, so nothing changes.
   Only the sizes do: `mp2_gradient.cpp` sized its buffers with the
   Cartesian `nbasis()`. That read past the end of the spherical buffers,
   and made a frozen-orbital check fire on every spherical run.
2. **Fock builds of a trial density lift in and project out.** The integral
   builders are Cartesian. `SCF::two_electron_fock` takes a working-basis
   density, lifts it (\(\mathbf T^{\mathsf T}\mathbf P\mathbf T\)), builds
   \(\mathbf G\), and returns \(\mathbf T\mathbf G\mathbf T^{\mathsf T}\).
   The SCF's direct build already did this. So did the UHF response code, in
   its own copy. One helper now serves every caller.
3. **Everything the derivative kernels contract is lifted once:**
   - the one-electron density;
   - the matrices in the overlap-derivative term;
   - each factor of the separable two-particle density.

The separable part needs a moment's thought. The ROHF gradient taught the
rule "never build a quantity from separately lifted factors", because
\(\mathbf T\mathbf T^{\mathsf T} \ne \mathbf I\): lifting \(\mathbf P^\alpha\),
\(\mathbf F^\alpha\) and \(\mathbf P^\alpha\) one by one and multiplying them
does not give the lift of \(\mathbf P^\alpha\mathbf F^\alpha\mathbf P^\alpha\).
That failure needs a matrix product that contracts a shared index. The
separable \(\Gamma_{pqrs} = P_{pq}\,D_{rs} - \tfrac12 P_{ps}\,D_{rq} + \dots\)
is an outer product. Every AO index belongs to exactly one factor, so lifting
each factor is the exact four-index lift.

The pair density is a four-index AO object in its own right. Lifting it
directly would cost \(n^5\). It is cheaper to rebuild it with lifted MO
coefficients, \(\mathbf C^{cart} = \mathbf T^{\mathsf T}\mathbf C\), since an
MO is represented exactly in the Cartesian functions:

\[
\phi_i = \sum_{\mu} C_{\mu i}\, \chi^{sph}_\mu
       = \sum_{a} (\mathbf T^{\mathsf T}\mathbf C)_{a i}\, \chi^{cart}_a .
\]

The back-transform is linear in each coefficient matrix, so rebuilding with
\(\mathbf C^{cart}\) gives the four-index lift exactly, at the cost of the
original build. In Cartesian mode every lift is the identity, and the code
reuses the one buffer.

### Frozen-Core MP2 Gradients

A frozen core is a routine saving: the core electrons' correlation barely
changes with the geometry, so `mp2_frozen` leaves them out. Its gradient is
not the all-electron one with orbitals deleted, though. With frozen orbitals
the correlation energy is no longer invariant to rotations between the frozen
and the active occupied orbitals, or between frozen and active virtuals. The
canonical orbital energies fix the split, so the gradient must carry the
response of that split.

**The two extra blocks.** Make the Lagrangian stationary with respect to a
rotation between a frozen orbital \(F\) and an active one \(A\) of the same
kind (both occupied, or both virtual). Such a rotation leaves the HF energy
unchanged; it is a rotation within the occupied (or virtual) space. In
canonical orbitals its only first-order effect on the reference is the Fock
difference \(\varepsilon_F - \varepsilon_A\). So that block of the orbital
Hessian is diagonal, and the condition is solved by division, not by a linear
solve (PySCF `grad/mp2.py`, `dco` and `dfv`):

\[
D_{FA} = \frac{I_{FA}}{\varepsilon_F - \varepsilon_A}, \qquad
D_{V_F V_A} = \frac{I_{V_F V_A}}{\varepsilon_{V_F} - \varepsilon_{V_A}},
\]

with \(\mathbf I\) the orbital Lagrangian over all orbitals. The blocks join
the relaxed density before its mean-field response is built. So they feed the
Z-vector right-hand side for the occupied–virtual rotations, and through it
everything after.

**Two orbital spaces.** The amplitudes \(T_{ij}^{ab}\), and so the pair
density and the active occupied–occupied and virtual–virtual blocks, live on
the active orbitals only. Everything about the response lives on all of them:
the Lagrangian \(\mathbf I\), the relaxed density with the blocks above, the
Z-vector, \(\mathbf W\), \(\zeta\), and the HF density inside the gradient. In
`src/post_hf/mp2_gradient.cpp`, `OrbitalSpace` holds one spin's full SCF
orbitals and where the active and frozen ones sit in them. `relaxed_dm1`
places the active blocks and fills the frozen–active ones. RMP2 and UMP2 (per
spin) both use the pair, and RI-MP2 goes through the same builders. With
nothing frozen the active indices are \(0 \ldots n_{mo}-1\), every placement is
the old corner assignment, and ten all-electron gradient cases came out
bitwise identical.

**Checks.** Against PySCF 2.15's analytic `MP2(frozen=…).Gradients()` on C1
water (6-31G, a frozen O 1s): 6.1e-10 Ha/Bohr for RMP2 and 3.4e-9 for UMP2 on
the cation. In spherical 6-31G\*: 2.6e-9. With a frozen virtual as well
(`mp2_frozen 0 12`): 2.3e-10. Drop the two blocks and the gradients are
3–6e-5 off. RI-MP2 is checked against finite differences of its own energy.
That check first missed by 3.5e-7, but so did the dense cases that matched
PySCF to 1e-9: the three-point stencil's own \(O(h^2)\) error. The five-point
stencil at \(h = 2\times10^{-3}\) Bohr brings all four to 2–4e-8, the
rounding floor of a 10-decimal energy at that step. When a reference
disagrees with a code that matches a second reference, test the first
reference.

**History.** Planck refused these gradients until 2026-12-23. For a while the
UMP2 builder did not refuse at all. With `mp2_frozen 1` on the water cation it
printed a gradient 0.045 Ha/Bohr off the energy finite difference, with no
warning. It finished because the HF densities it reads include the frozen
core, so the result was wrong rather than obviously broken.

Both RKS and UKS double-hybrid gradients now support frozen core (`mp2_frozen`)
and density fitting (`mp2_use_ri` / `scf_ri_jk`) in addition to conventional
all-active integrals (`src/dft/ks_evaluator.cpp`, `src/dft/udh_driver.cpp`,
`src/dft/dh_integrals.cpp`). Historically, both branches refused `mp2_frozen`
and `mp2_use_ri`, and for a while the RKS branch checked only for solvent so
`mp2_frozen 1` ran and printed a gradient 6.2e-5 Ha/Bohr off its own energy
finite difference (`mp2_use_ri` was off by 4.8e-7). Both branches now share a
single guard `validate_dh_gradient_pt2_options` (`src/dft/capabilities.cpp`),
which today refuses only `mp2_with_t2 .false.`. The
lesson still stands: when two code paths compute the same physics, give them
one guard. Two copies drift apart.

### Checking an Analytic Gradient Against the Right Reference

The spherical MP2 gates first compared with PySCF's analytic
`mp2.Gradients`, and on every low-symmetry fixture they missed by about
\(10^{-7}\) Ha/Bohr (up to \(4\times10^{-7}\) on the CH\(_3\) radical). A
gap of that size can mean a missing term. The way to find out whose number is
wrong is a fourth-order finite difference of the energy, from both codes:

| CH\(_3\) radical UMP2, C \(x\) | Ha/Bohr |
|---|---|
| Planck analytic | 0.02771020 |
| Planck energy FD | 0.027710192 |
| PySCF energy FD | 0.027710197 |
| PySCF 2.13 / 2.14 analytic | 0.0277106087 |
| PySCF 2.15 analytic | 0.0277102033 |

Planck's analytic gradient, its own FD and PySCF's FD all agree. PySCF's
analytic gradient was the odd one out. The cause was in its Krylov solver:
a fixed linear-dependence threshold stopped the CPHF/Z-vector solve early,
while it reported convergence. That is why tightening the CPHF tolerance
changed nothing. The fix (pyscf/pyscf#3334) is in 2.15.0. The water fixture,
with only three independent components, showed a gap of just
\(1.4\times10^{-8}\) and would never have exposed this.

Two lessons carry over:

- **Reference against the quantity being differentiated.** An energy FD
  tests the gradient directly. Another program's analytic gradient tests it
  only as far as that program is right.
- **Use a C1 fixture.** High symmetry hides whole classes of error.

### Double-Hybrid Analytic Gradients

A double hybrid brings the two preceding gradient problems together: its
orbitals come from Kohn-Sham DFT, but its energy also contains a perturbative
correlation correction. The KS energy is stationary with respect to those
orbitals; the added PT2 energy is not. Consequently, **adding a scaled MP2
energy does not mean adding a scaled HF-MP2 gradient**. The response equations
must describe the KS reference that actually generated the orbitals.

Planck follows the stationary-Lagrangian construction of Neese, Schwabe and
Grimme, *J. Chem. Phys.* **126**, 124115 (2007), DOI `10.1063/1.2712433`.
Equation numbers in this subsection refer to that paper. The formulas below
are its closed-shell realization in Planck's storage and density conventions;
the landed contracts and validation record are in
[the double-hybrid gradient guide](DOUBLE_HYBRID_GRADIENTS.md). The detailed
derivation and active optimization ledger remain in
[DH_IMPLEMENTATION.md](DH_IMPLEMENTATION.md).

#### Start with the Energy Being Differentiated

For B2PLYP, the electronic energy is

\[
E_{\mathrm{DH,elec}} = T_s+V_{ne}+E_J
+0.53E_x^{HF}+0.47E_x^{B88}+0.73E_c^{LYP}
+0.27E_c^{MP2}.
\]

The first six terms define the hybrid SCF reference. Only after that SCF
converges is the MP2 correlation evaluated, using its KS orbitals and orbital
energies. Nuclear repulsion is added once to obtain the molecular total:

\[
E_{\mathrm{DH}}=E_{\mathrm{KS}}+cE_c^{MP2},\qquad
g_{\mathrm{DH}}^x=g_{\mathrm{KS}}^x+\Delta g_{\mathrm{PT2}}^x.
\]

Here \(c=0.27\), while the exact-exchange fraction is \(a_x=0.53\).
These coefficients have different jobs. \(c\) scales the correlation
correction; \(a_x\) belongs to the KS operator and its response. Neither
coefficient multiplies the entire MP2 total energy. The combined `b2plyp`
libxc functional already supplies the B88/LYP mixture: a separate correlation
setting must not add another semilocal correlation contribution.

Use occupied spatial indices \(i,j,k\), virtual indices \(a,b,c\), and
general MO indices \(p,q\). The coefficients obey \(C^TSC=I\), with occupied
columns first. In this subsection \(P=2C_oC_o^T\) is explicitly the **total
RKS density**, not a one-spin occupied projector. Define
\(A:B=\sum_{pq}A_{pq}B_{pq}\), an elementwise contraction, and

\[
J[Q]_{\mu\nu}=\sum_{\kappa\tau}(\mu\nu|\kappa\tau)Q_{\kappa\tau},\qquad
K[Q]_{\mu\nu}=\sum_{\kappa\tau}(\mu\kappa|\nu\tau)Q_{\kappa\tau}.
\]

Then the physical reference operator is

\[
F_{\mathrm{KS}}=h+J[P]-\frac{a_x}{2}K[P]+V_{xc}[P].
\]

This fixes the factors used below. A formula written for an occupancy-one
projector cannot be substituted without converting its density convention.

#### Amplitudes, Difference Density, and Stationarity

Planck stores the unscaled spatial amplitudes in `[i,j,a,b]` order:

\[
t_{ij}^{ab}=\frac{(ia|jb)}{\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b},\qquad
E_c^{MP2}=\sum_{ijab}(ia|jb)(2t_{ij}^{ab}-t_{ij}^{ba}).
\]

The paper's scaled amplitudes and a useful pair coefficient are

\[
\widetilde t_{ij}^{ab}=\frac{2c}{1+\delta_{ij}}
(2t_{ij}^{ab}-t_{ij}^{ba}),\qquad
\Theta_{ij}^{ab}=(1+\delta_{ij})\widetilde t_{ij}^{ab}.
\]

Eqs. 37–39 give the unrelaxed difference-density blocks:

\[
D'_{ij}=-\sum_{kab}(1+\delta_{ik})\widetilde t_{ik}^{ab}t_{kj}^{ba},
\qquad
D'_{ab}=\sum_{i\le j,c}
\left(\widetilde t_{ij}^{ac}t_{ij}^{bc}
+\widetilde t_{ij}^{ca}t_{ij}^{cb}\right),\qquad D'_{ia}=D'_{ai}=0.
\]

The occupied contraction uses \(t_{kj}^{ba}\), and the virtual contraction
uses an unordered occupied-pair sum. These are indexing rules, not optional
algebraic simplifications. Each product contains one scaled amplitude, so
\(D'\) is linear in \(c\). For physical amplitudes,
\(t_{ij}^{ab}=t_{ji}^{ba}\) and \(\operatorname{Tr}D'=0\): correlation moves
population from occupied to virtual orbitals without changing electron count.

Why introduce this density? The stationary Eq. 11 functional can be organized as

\[
\mathcal H_{11}=\mathcal H_{\mathrm{pair}}+D':F_{\mathrm{KS,MO}},\qquad
\mathcal H_{\mathrm{pair}}=\sum_{ijab}\Theta_{ij}^{ab}(ia|jb).
\]

At the canonical amplitude solution, the pair part is \(2cE_c^{MP2}\)
and \(D':\epsilon=-cE_c^{MP2}\). Their sum is the desired correction.
The factor of two in the pair part is therefore necessary, not a duplicate
energy contribution. The amplitude derivatives of these two parts cancel;
neither part is separately stationary. This is a useful teaching example of
why matching the value of an energy at one geometry is weaker than matching
the functional whose derivative is taken.

#### The KS Z-Vector: Which Response Operator?

Let \(f_{xc}[Q]\) denote the fixed-geometry derivative of the XC potential
in density direction \(Q\). Two related operators enter the implementation:

\[
\mathscr K[Q]=J[Q]-\frac{a_x}{2}K[Q]+f_{xc}[Q],
\]

\[
R(Q)=4J[Q]-a_x\{K[Q]+K[Q]^T\}+4f_{xc}[Q].
\]

The first is the physical Fock response. The second is Eq. 41's closed-shell
adjoint response; for symmetric \(Q\), \(R(Q)=4\mathscr K[Q]\).
Planck's callbacks return unscaled J, K, and XC responses. The Eq. 41 wrapper
owns the factors of four. In particular, the analytic XC Hessian-vector
callback must not apply that factor a second time.

The amplitude part of Eq. 40 is easiest to understand by differentiating all
four coefficients in \(\mathcal H_{\mathrm{pair}}\). At fixed AO integrals
and fixed \(\Theta\), write \(\delta C=CU\) and define

\[
\delta\mathcal H_{\mathrm{pair}}=\sum_{pq}G_{pq}U_{pq},
\]

\[
G_{pq}=\sum_{klab}\Theta_{kl}^{ab}\left[
\delta_{qk}(pa|lb)+\delta_{qa}(kp|lb)
+\delta_{ql}(ka|pb)+\delta_{qb}(ka|lp)\right].
\]

Virtual labels in the Kronecker deltas mean their full MO columns. A real
occupied–virtual rotation has \(U_{ai}=X_{ai}\), \(U_{ia}=-X_{ai}\), so

\[
L_{ai}=[C_v^TR(CD'C^T)C_o]_{ai}+G_{ai}-G_{ia}.
\]

This literal four-coefficient derivative is the production convention. It
already contains both occupied-coefficient contributions; adding the old
separately named “internal” amplitude bracket would count a contribution twice.

For an arbitrary trial rotation \(X\), the orbital Hessian acts as

\[
\delta P_X=2(C_vXC_o^T+C_oX^TC_v^T),
\qquad
(AX)_{ai}=(\epsilon_a-\epsilon_i)X_{ai}
+[C_v^T\mathscr K[\delta P_X]C_o]_{ai}.
\]

Planck solves **\(AZ=-L\)** in this DH convention. This sign belongs to
the definition of \(L\) above; it is not inferred from the generic MP2
Z-vector notation earlier in this section. For any direction \(X\), the
stationary pairing is \(L:X+Z:AX=0\). The production solve
(`solve_dh_zvector`, `src/dft/dh_zvector.h`) is **matrix-free**: restarted
GMRES calls the action \(AX\) above directly, preconditioned by the
orbital-energy gaps \(\epsilon_a-\epsilon_i\). It never forms a column of
\(A\), and if GMRES fails to converge the run fails rather than silently
switching to a dense solve. A dense reference solve exists only in the tests,
built from the *same* action applied to unit directions, to check the
matrix-free answer. After the solve, the gradient contract
re-applies \(A\) to \(Z\) and rejects a residual above \(10^{-9}\). A small
residual verifies the solve; independent directional derivatives are still
needed to verify the RHS and Hessian themselves.

#### Relaxed Density and the Overlap Blocks

Eq. 28 first places Z in a *raw vo block*. The adapter used for symmetric
AO operators is

\[
D_{\mathrm{raw}}=\begin{pmatrix}D'_{oo}&0\\Z&D'_{vv}\end{pmatrix},\qquad
D_s=\begin{pmatrix}D'_{oo}&Z^T/2\\Z/2&D'_{vv}\end{pmatrix},\qquad
D_{\mathrm{AO}}=CD_sC^T.
\]

For symmetric \(M\), \(D_{\mathrm{raw}}:M=D_s:M\). Putting a full Z
in both off-diagonal blocks doubles its operator contraction. Notice also
that this relaxed correction density is not the trial density \(\delta P_X\)
used in the Hessian: those objects serve different derivatives.

The overlap term needs a second adapter. Write \(s^x=C^TS^xC\). The paper's
metric connection assigns \(U_{oo}=-s_{oo}^x/2\),
\(U_{vv}=-s_{vv}^x/2\), \(U_{ia}=-s_{ia}^x\), and \(U_{ai}=0\).
Inserting that connection into the same four-coefficient derivative gives

\[
B_{ij}=-G_{ij}/2,\qquad B_{ab}=-G_{ab}/2,\qquad
B_{ia}=-G_{ia},\qquad B_{ai}=0.
\]

The complete raw Eqs. 42–45 blocks are

\[
\begin{aligned}
W_{ij}&=-\tfrac12[C^TR(D_{\mathrm{AO}})C]_{ij}
-\tfrac12D'_{ij}(\epsilon_i+\epsilon_j)+B_{ij},\\
W_{ab}&=-\tfrac12D'_{ab}(\epsilon_a+\epsilon_b)+B_{ab},\\
W_{ia}&=B_{ia},\qquad W_{ai}=-\epsilon_iZ_{ai}.
\end{aligned}
\]

Only after assembling these differently oriented blocks does Planck form

\[
W_s=\tfrac12(W_{\mathrm{raw}}+W_{\mathrm{raw}}^T),\qquad
W_{\mathrm{AO}}=CW_sC^T,\qquad g_S^x=W_{\mathrm{AO}}:S^x.
\]

Here W already contains the negative metric signs. Unlike an unsigned
energy-weighted density used with an explicit minus sign, it enters the final
contraction with a **plus** sign. The test is contraction equivalence,
\(W_{\mathrm{raw}}:s^x=W_s:s^x\), not equality of the raw ov and vo blocks.
One may choose a symmetric metric connection instead, but then the non-Z and
Z contributions must both be transformed. Mixing those conventions can make
two individually correct overlap expressions appear inconsistent.

#### Two-Electron Terms: Separable and Nonseparable

In chemists' AO ordering, Eqs. 46–47 supply two correction tensors. In the
following formulas D means \(D_{\mathrm{AO}}\), while P remains the ground
total density:

\[
\Gamma^{\mathrm{sep}}_{\mu\nu\kappa\tau}
=D_{\mu\nu}P_{\kappa\tau}
-\frac{a_x}{2}D_{\mu\kappa}P_{\nu\tau},
\]

\[
\Gamma^{\mathrm{NS}}_{\mu\nu\kappa\tau}
=\sum_{ijab}C_{\mu i}C_{\nu a}C_{\kappa j}C_{\tau b}\Theta_{ij}^{ab}.
\]

“Separable” means a product of two one-particle densities. Its contraction
with an ERI tensor is \(D:J[P]-a_xD:K[P]/2\), the two-electron partner of
\(D:F_{\mathrm{KS}}\). It therefore uses the hybrid exchange fraction, not
full HF exchange. The nonseparable term instead carries the correlated
\((ia|jb)\) pair structure and is not multiplied by \(a_x\).

These are correction-only tensors: the SCF reference pair density is excluded.
The raw tensors are averaged over ERI permutation symmetries before contraction,
preserving their pairing with symmetric derivative integrals. No additional
global factor of one half belongs to this correction contraction.

#### XC-II: Fixed Matrices Do Not Mean Fixed Functions

The remaining explicit XC contribution differentiates the scalar

\[
\Phi[P,D]=D:V_{xc}[P]\approx\sum_g w_g\ell_g,\qquad
\ell=f_\rho\rho_D+2f_\sigma\nabla\rho_P\cdot\nabla\rho_D.
\]

Here \(f(\rho,\sigma)\) is the unpolarized XC energy density per volume,
\(\sigma=|\nabla\rho_P|^2\), and
\(\rho_Q(\mathbf r)=\sum_{\mu\nu}Q_{\mu\nu}\chi_\mu(\mathbf r)\chi_\nu(\mathbf r)\).
The AO coefficient matrices P and D are held numerically fixed. Their basis
functions still move with the nuclei, so both densities change on the grid.

For a GGA, put \(p=\nabla\rho_P\), \(d=\nabla\rho_D\), and \(s=p\cdot d\).
The chain rule for any change in these density fields is

\[
\begin{aligned}
\delta\ell={}&\rho_D(f_{\rho\rho}\delta\rho_P
+2f_{\rho\sigma}p\cdot\delta p)
+2s(f_{\rho\sigma}\delta\rho_P
+2f_{\sigma\sigma}p\cdot\delta p)\\
&+f_\rho\delta\rho_D
+2f_\sigma(\delta p\cdot d+p\cdot\delta d).
\end{aligned}
\]

This organizes the complete XC-II nuclear derivative into four channels:

| Channel | What changes while P and D stay fixed? |
|---|---|
| P-side AO-center term | The reference density and its gradient inside the XC potential |
| D-side AO-center term | The density and gradient against which that potential is contracted |
| Becke partition term | The quadrature partition weight along the moving point's path |
| Owner-point translation term | The integrand sampled by a point attached to a moving atom |

For the first two channels, evaluate the chain rule at a fixed laboratory
point using AO-center derivatives. For translation in direction q, use
\(\delta\rho_P=p_q\), \(\delta p=H_P(:,q)\),
\(\delta\rho_D=d_q\), \(\delta d=H_D(:,q)\), where H denotes a density
Hessian. This is why the GGA point-motion term needs AO Hessians; first AO
derivatives alone do not suffice. LDA follows by setting all sigma derivatives
to zero.

If point g belongs to atom B and \(w_g=w_g^{atom}b_g\), the two moving-grid
channels are

\[
G_{\mathrm{Becke}}^{Aq}=\sum_g w_g^{atom}\dot b_g^{Aq}\ell_g,\qquad
G_{\mathrm{point}}^{Aq}=\sum_g w_g\delta_{A,B(g)}\partial_q\ell_g.
\]

Planck's \(\dot b\) already includes the partition's spatial change along
the moving point. Adding another spatial Becke derivative would count that
motion twice. Conversely, omitting the D-side AO term differentiates only
part of \(D:V_{xc}[P]\). The complete result is
\(G_{\mathrm{XC-II}}=G_P+G_D+G_{\mathrm{Becke}}+G_{\mathrm{point}}\).
No live matrix derivative \(D^x:V_{xc}\), separate XC-I correction, or extra
Z-multiplier derivative is appended: orbital and amplitude response have
already been eliminated into the stationary objects.

#### Final Assembly and Code Map

All these pieces meet in the correction-only Eq. 33 contraction:

\[
\boxed{\Delta g_{\mathrm{PT2}}^x
=D_{\mathrm{AO}}:h^x+W_{\mathrm{AO}}:S^x
+\Gamma^{\mathrm{sep}}:V^x+\Gamma^{\mathrm{NS}}:V^x
+G_{\mathrm{XC-II}}^x.}
\]

Here \(V^x\) is the AO ERI derivative tensor, not the XC potential. The
ordinary KS gradient already owns nuclear repulsion and every reference
term. The correction already carries c through the scaled amplitudes and
the resulting linear response solution; it is not multiplied by c again.

| Stage | Implementation |
|---|---|
| KS orbitals and unscaled PT2 amplitudes | `apply_post_ks_double_hybrid_correction` in `src/dft/ks_evaluator.cpp`; `src/post_hf/mp2_rmp2.cpp` |
| Tilde amplitudes and D-prime | `build_dh_pt2_amplitude_density` in `src/dft/dh_pt2_gradient.cpp` |
| KS response, literal RHS, Hessian | `build_dh_eq41_response_density`, `build_dh_eq40_amplitude_rhs`, `build_dh_lagrangian_rhs`, `apply_dh_eq27_hessian` in the same file |
| Relaxed D and raw/symmetric W | `build_dh_relaxed_difference_density`, `build_dh_eq47_pair_metric_overlap_density`, `build_dh_overlap_density_adapter` |
| Two-electron correction tensors | `build_dh_eq46_47_two_particle_density` |
| Complete XC geometry channels | `DHEq33CompleteXCIIGradient`; XC response uses `src/dft/analytic_hessian.cpp`, with AO/grid derivative helpers in `src/dft/dft_gradient.cpp` |
| Checked assembly and final KS + PT2 sum | `DHGradientDriverContract` in `src/dft/dh_pt2_gradient.h`; restricted gradient branch in `src/dft/ks_evaluator.cpp` |

All inputs must belong to the same converged geometry and MO ordering.
The driver solves Z, binds direct h, S, and ERI derivative *contractions*
(next subsection), and passes them into the typed contract. The contract
independently checks the RHS and Z residual. The final KS and PT2 gradients
are summed in a common frame and rotated once to the requested output frame.
There is no `RMP2Lagrangian` full-minus-reference bridge.

#### Never Forming the Four-Index Objects

Read literally, Eq. 33 suggests four large objects: the AO derivative
integrals \(V^x\) for every nuclear coordinate (\(3N_{atom}N_{AO}^4\)), the
AO pair density \(\Gamma^{\mathrm{NS}}\) (\(N_{AO}^4\)), the full MO ERI
tensor for the RHS, and a dense \((ov)\times(ov)\) Hessian. The restricted
production path forms none of them. Each one is only ever *contracted*, and
a contraction can consume its operands piece by piece.

| Literal object | What production does instead |
|---|---|
| \(h^x\), \(S^x\), \(V^x\) per coordinate | Contracted as each derivative integral is computed (`contract_dh_eq33_one_electron_overlap_direct`, `contract_dh_eq33_two_electron_direct`) |
| \(\Gamma^{\mathrm{sep}}\) | Never stored. It is a product of the matrices D and P with the scalar \(a_x\), so its coefficient is evaluated on the fly during the ERI-derivative traversal |
| \(\Gamma^{\mathrm{NS}}\) | Back-transformed for a few bra shells at a time and contracted by the shared gradient loop (`contract_dh_eq47_direct`) |
| Full MO ERI tensor | Only the five MO sectors the Eq. 40 RHS reads: `ovov`, `vvov`, `ooov`, `ovvv`, `ovoo` (`DHMolecularERIBlocks`) |
| Canonical \(t_{ij}^{ab}\) | A pair-packed, scratch-backed tile source (`RMP2T2TileSource`), with no resident amplitude array |
| Orbital Hessian \(A\) | Applied matrix-free inside GMRES (previous subsections) |

None of this is an approximation. A contraction \(\sum_{\mu\nu\kappa\tau}
\Gamma_{\mu\nu\kappa\tau}V^x_{\mu\nu\kappa\tau}\) gives the same number
whether \(\Gamma\) arrives whole or in blocks. Only the summation order
changes, which is why the water and C1 H2O2 finite-difference gates were
re-run after each step of the streaming work rather than relaxed. The
Eq. 47 contraction is also checked against the literal sum over all ordered AO
quartets on a small basis.

On the conventional integral path, one \(N_{AO}^4\) object remains: the AO ERI
tensor from which the five MO sectors are transformed. When `mp2_use_ri` is
enabled, the RI-DH gradient backend (`dh_eq40_integral_source` and
`contract_dh_eq47_fitted` in `src/dft/dh_integrals.cpp`) replaces that
conventional AO ERI tensor with fitted 3-center RI integrals and differentiates
the RI-DH energy expression directly.

#### What Makes a Convincing Gradient Test?

There are three complementary levels of evidence:

1. **Algebraic invariants** check amplitude permutations, trace-zero D-prime,
   scaling with c, raw-to-symmetric contraction equivalence, and isolated J,
   K, and XC factors.
2. **Fixed-functional directional differences** check a declared scalar or
   operator while explicitly holding amplitudes, coefficients, or AO matrices
   fixed as appropriate. Amplitude-response and orbital-response cancellation
   must be tested in the same functional and coordinate convention.
3. **Molecular total-energy differences** rerun SCF and PT2 at every displaced
   geometry, then compare \([E(R+h)-E(R-h)]/(2h)\) with the assembled analytic
   derivative for every coordinate.

Individually differentiating live D, W, and Gamma objects and adding their
responses to Eq. 33 is not the third test: those responses have already been
eliminated by stationarity. Similarly, copying amplitudes into independently
optimized endpoint orbitals does not hold the same tensor fixed when the
occupied and virtual subspaces rotate.

Planck's production B2PLYP/STO-3G checks use Cartesian AOs, ultrafine quadrature,
and disabled symmetry. All coordinates pass a \(5\times10^{-8}\) Ha/Bohr
tolerance at both central-difference steps:

| Molecule | Coordinates | Max error at \(h=10^{-4}\) Bohr | Max error at \(h=2\times10^{-4}\) Bohr |
|---|---:|---:|---:|
| Water | 9 | \(1.45\times10^{-8}\) Ha/Bohr | \(1.70\times10^{-8}\) Ha/Bohr |
| Nonplanar C1 H2O2 | 12 | \(9.03\times10^{-9}\) Ha/Bohr | \(1.34\times10^{-8}\) Ha/Bohr |

The nonsymmetric molecule matters: symmetry can hide off-diagonal orientation
or cancellation errors. The normal-output audit is
`tests/dh_cartesian_fd_audit.py`; its energy differences use full-precision
JSON results, not rounded printed energies. This validation compares Planck's
gradient with Planck's energy, not an external DH analytic-gradient routine.

**Current scope.** Production supports both restricted (RKS) and unrestricted
(UKS) global-DH analytic gradients with LDA/GGA XC-II, in Cartesian and
spherical bases, with conventional or RI integrals (`mp2_use_ri` / `scf_ri_jk`)
and all-active or frozen-core orbitals (`mp2_frozen`). Geometry optimization,
transition-state search (`tsopt`), IRC (`irc`/`tsirc`), and semi-numerical
frequencies all share the full DH gradient callback (`src/dft/capabilities.cpp`,
`src/dft/ks_evaluator.cpp`). Displaced SCF calculations retain the user's
requested iteration limit. Frequencies are central differences of analytic
gradients, not an analytic DH Hessian. Range-separated DH gradients, solvent
response, DH response workflows, and general meta-GGA
or independently spin-scaled DH gradient extensions remain outside scope.

#### The Unrestricted Extension

The UKS double-hybrid gradient (`src/dft/udh_*.cpp`, driven by
`build_udh_gradient_correction`) differentiates the same stationary
functional. Every object above reappears per spin. What changes is which
factors survive, and that makes it a good exercise in reading the restricted
formulas critically: each factor of 2 or 4 above encoded *closed-shell
pairing*, not the physics.

**Densities are physical per-spin matrices.** Instead of
\(P=2C_oC_o^T\), each spin has \(P^\sigma=C^\sigma_oC^{\sigma T}_o\) with
its own coefficients, and the spin Fock operator is

\[
F^\sigma=h+J[P^\alpha+P^\beta]-a_xK[P^\sigma]+V_{xc}^\sigma[P^\alpha,P^\beta].
\]

The exchange prefactor is \(a_x\), not \(a_x/2\): the half in the restricted
operator only compensated for \(K\) acting on a doubly occupied density.
Raw spin MO matrices must be transformed to the AO basis *before* they are
summed. Alpha and beta have different MO frames, so adding them in the MO
basis is meaningless.

**Three amplitude blocks.** The UMP2 amplitudes split into \(t^{\alpha\alpha}\),
\(t^{\alpha\beta}\), and \(t^{\beta\beta}\). The same-spin blocks are
antisymmetric in both index pairs; the opposite-spin block has no symmetry.
With direct (not antisymmetrized) integrals \(g\), the stationary functional
becomes

\[
\mathcal H=c\,T^{\alpha\alpha}\!:g^{\alpha\alpha}
+2c\,T^{\alpha\beta}\!:g^{\alpha\beta}
+c\,T^{\beta\beta}\!:g^{\beta\beta}
+\sum_\sigma D'^\sigma\!:F^\sigma_{\mathrm{MO}}.
\]

The same-spin weight is \(c\), not \(2c\), because antisymmetry already
doubles the direct contraction: \(T^{\alpha\alpha}\!:g^{\alpha\alpha}=
2E^{\alpha\alpha}_c\). The restricted identities therefore survive
block by block: the pair part is \(2cE_c^{MP2}\), \(\sum_\sigma
D'^\sigma\!:\epsilon^\sigma=-cE_c^{MP2}\), and their sum is \(cE_c^{MP2}\).
`build_udh_pt2_stationary_contract` asserts all three for the converged
amplitudes. In \(D'\), same-spin products carry \(\mp\tfrac12c\) on the
\(oo\)/\(vv\) blocks, while each opposite-spin product contributes \(\mp c\) to
*both* spins' densities, since one \(\alpha\beta\) pair moves one electron of
each spin.

**The response couples the spins only through Coulomb and the XC kernel.**
For a trial rotation \(X^\sigma\), define
\(\delta P^\sigma=C^\sigma_vX^\sigma C^{\sigma T}_o+\text{h.c.}\). There is no
factor of 2 here, unlike the restricted \(\delta P_X\). The spin Fock
response is

\[
\delta F^\sigma=J[\delta P^\alpha+\delta P^\beta]-a_xK[\delta P^\sigma]
+f_{xc}^{\sigma\alpha}\delta P^\alpha+f_{xc}^{\sigma\beta}\delta P^\beta,
\]

and \((AX)^\sigma_{ai}=(\epsilon^\sigma_a-\epsilon^\sigma_i)X^\sigma_{ai}
+[C^{\sigma T}_v\delta F^\sigma C^\sigma_o]_{ai}\). Exact exchange never
mixes spins, so all \(\alpha\)–\(\beta\) coupling comes from \(J\) and the
cross-spin kernel \(f_{xc}^{\alpha\beta}\). The XC part is the same analytic
polarized Hessian-vector product that UKS SOSCF uses
(`compute_analytic_xc_hessian_vector_product_polarized`).

**The Z-vector system is joint, and solved by the restricted solver.** The
unknowns are packed alpha block first, then beta, in one linear system
\(Az=-\ell\). The UKS solver (`solve_udh_zvector`) hands that packing, the
action above and the alpha|beta orbital-energy gaps to the same matrix-free
GMRES the restricted path uses (`solve_packed_zvector`), so \(A\) is never
formed. Writing \(Az\) rather than \(A^Tz\) relies on \(A\) being symmetric;
the physical joint Hessian is, and the tests check it on every fixture
against a dense \(A\) built from the same action. GMRES assumes neither
positive definiteness nor a shift: a singular response fails to converge and
is reported as an error, with no dense fallback. The driver rejects a Z
residual above \(10^{-10}\), scaled by the RHS size.

**Relaxed density, W, and the pair density follow the restricted pattern
per spin.** The relaxed density puts \(D'^\sigma\) in the \(oo\)/\(vv\)
blocks and \(z^\sigma\) in \(vo\) (`build_udh_relaxed_difference_density`).
The energy-weighted overlap density uses each spin's own Fock and response
(`build_udh_overlap_density`). The separable pair term becomes
\(D\,P-a_x\sum_\sigma D^\sigma_{\mu\kappa}P^\sigma_{\nu\tau}\), with total
\(D\) and \(P\) in the Coulomb part and same-spin products in the exchange
part. The nonseparable term back-transforms the three amplitude blocks
with weights \(c,2c,c\) (`build_udh_two_particle_density`). XC-II differentiates
\(\sum_g w_g\sum_\sigma v_{xc}^\sigma(P)\rho_{D^\sigma}\). For a GGA, the
variables are \((\rho_\alpha,\rho_\beta,\sigma_{\alpha\alpha},
\sigma_{\alpha\beta},\sigma_{\beta\beta})\). The cross invariant
\(\sigma_{\alpha\beta}=\nabla\rho_\alpha\cdot\nabla\rho_\beta\) appears once in
the functional, but its density-direction partner is
\(\nabla\rho_\alpha\cdot\nabla\rho_{D^\beta}+\nabla\rho_\beta\cdot\nabla\rho_{D^\alpha}\),
and differentiating that produces four chain-rule terms rather than two.
That term is the easiest one in the unrestricted XC-II to drop.

**It shares the restricted engines, except for the amplitudes.** The memory
work of the previous subsection carries over spin by spin. The AO pair
density is contracted in the same bra-shell batches, the Z-vector goes
through the same matrix-free GMRES, and the MO integrals are the same five
Eq. 40 sectors, built once for each spin pair (\(\alpha\alpha\),
\(\alpha\beta\), \(\beta\beta\)), and the RI-DH path replaces the
conventional AO ERI tensor with fitted 3-center integrals when `mp2_use_ri` is
enabled (`src/dft/udh_driver.cpp`). What remains specific to UKS is that the
UMP2 amplitudes are resident arrays and the pinned grid below is required
(`docs/UDH_GRADIENT_ONE_ARCHITECTURE.md`).

**Why one grid is pinned.** An analytic gradient includes the motion of the
quadrature itself (the Becke and owner-point channels of XC-II). It can only
be as good as the grid's behaviour under displacement and rotation. On
Planck's default pruned grid, the UKS DH gradient was not *covariant*: rotating
the molecule changed the computed forces beyond a rigid rotation. The worst
errors were \(2.2\times10^{-5}\) Ha/Bohr on C1 H2O2\(^+\) and
\(6.9\times10^{-6}\) on HO2, against a \(2\times10^{-6}\) covariance limit. The
qualified `g4-3-v4` pruning policy, at 135 radial shells, brings the same
cases to \(1.1\times10^{-7}\) and \(9.3\times10^{-8}\). The policy was
selected on fixed-density XC energy, potential, and kernel contractions, and
then passed a blind suite frozen before its first run
(`docs/DFT_GRID_CONVERGENCE.md`). The driver therefore refuses a UKS DH
gradient on any other grid (`validate_qualified_uks_dh_grid`): a displaced or
user-overridden grid would silently leave the qualified regime. The lesson
generalizes. Once a method differentiates its own quadrature, grid choice
stops being a speed/accuracy dial and becomes part of the method's
correctness contract.

**Validation and scope.** On V4, fourth-order total-energy finite
differences agree on the three difficult open-shell B2PLYP/STO-3G cases (C1
H2O2\(^+\), HO2, an asymmetric water cation) to at worst
\(2.7\times10^{-9}\) Ha/Bohr, against the same \(5\times10^{-8}\)
threshold the restricted path meets. Translation errors are below
\(6\times10^{-13}\). The acceptance suite also checks coefficient scaling,
rotation, and the closed-shell reduction: a singlet run through the UKS
path must reproduce the restricted gradient.
Production supports UKS global-DH gradients, geometry optimization, transition-state
search, IRC, and semi-numerical frequencies, in Cartesian or spherical bases,
with conventional or RI integrals (`mp2_use_ri` / `scf_ri_jk`) and all-active
or frozen-core orbitals (`mp2_frozen`), requiring stored T2, zero PT2 level
shift, no solvent, no range separation, and the pinned grid. See
[the double-hybrid gradient guide](DOUBLE_HYBRID_GRADIENTS.md).

---

## 16. Coupled Cluster in Planck

Planck's coupled-cluster support comes from **two independent sources**, and
keeping them apart is the first thing to understand about this section:

| | hand-written | **generated** |
|---|---|---|
| written by | a person, in `src/post_hf/cc/*.cpp` | `ccgen`, at build time |
| covers | CCSD, CCSDT (R and U) | any rank up to `PLANCK_CC_MAXORDER` |
| lives in | the repository | `build/generated/cc/*.cpp` |
| amplitudes | spin-orbital or wedge-packed | dense spatial (RCC) or spin-blocked (UCC) |

The hand-written solvers came first and are the teaching material — §16's worked
examples all use them. **The generated path is what scales**: the CC equations
are derived symbolically in Python and emitted as C++ (see
`docs/CCGEN_TEACHING_GUIDE.md`), so CCSDTQ and beyond exist without anyone
typing a quadruples residual.

### The hand-written paths

- **RCCSD** — a conventional iterative amplitude solver in the spin-orbital
  basis for canonical closed-shell RHF references. (Note: `correlation ccsd(t)`
  routes to the **generated** spatial rank-2 solver `PostHF::RCCGEN` via
  `run_rccgen` and then adds `compute_rccsd_t_energy`; see "Perturbative
  Triples: CCSD(T)" below)
- **RCCSDT** — dual-backend: a determinant-space teaching prototype for small
  systems and a staged tensor solver for larger systems; the default routing is
  chosen automatically by `choose_rccsdt_backend`, and a `TensorOptimized` entry
  point routes to the generated kernels via `rccsdt_backend optimized` in `%begin_scf`
- **UCCSD** — a teaching-oriented small-system determinant-space solver for
  canonical UHF references
- **UCCSDT** — the corresponding determinant-space triples extension for
  canonical UHF references

### The generated paths, and how to ask for them

There are two generated routes, `PostHF::RCCGEN` and `PostHF::UCCGEN`; the
**excitation rank rides separately** on `OptionsSCF._cc_generated_rank`, so a new
rank needs no new enum member and no new driver branch. The ceiling is
`PLANCK_CC_MAXORDER` alone. One table in `src/io/io.cpp`
(`generated_cc_keyword`) gives every keyword its route, rank and whether (T)
follows, so the three cannot drift apart.

The spellings follow one rule on both sides: every rank 2–6 has an `X_gen`
name, and the plain method name means the generated
route only where no hand-written solver claims it (ranks 4–6).

| rank | restricted (`RCCGEN`) | unrestricted (`UCCGEN`, needs `-DPLANCK_CC_UCC=ON`) |
|---|---|---|
| 2 | `ccsd_gen` (every build) | `uccsd_gen` |
| 2 + (T) | `ccsd(t)` | `uccsd(t)` |
| 3 | `ccsdt_gen` (needs `-DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON`) | `uccsdt_gen` |
| 4 | `ccsdtq_gen`, `ccsdtq` | `uccsdtq_gen`, `uccsdtq` |
| 5 | `ccsdtqp_gen`, `ccsdtqp` | `uccsdtqp_gen`, `uccsdtqp` |
| 6 | `ccsdtqph_gen`, `ccsdtqph` | `uccsdtqph_gen`, `uccsdtqph` |

`cc2`–`cc6` and `ucc2`–`ucc6` are refused, with the spelled name in the message: in
the literature CC2, CC3 and CCn are cheaper approximate models, which Planck does not
have (`docs/CC_APPROXIMATE_MODELS_SCOPE.md`).

Two asymmetries that look like oversights and are not:

- **Both `ccsd` and `ccsd_gen` exist.** `ccsd` runs the hand-written
  spin-orbital RCCSD; `ccsd_gen` runs the generated spatial one, built in every
  build. For a long time there was no generated rank 2, because the
  hand-written RCCSD covered it and a generated one had no consumer. (T)
  became that consumer: the generated route hands spatial t1/t2 straight to
  the triples kernel, and it is 48–59× faster, so `ccsd(t)` runs it. `uccsd_gen`
  exists in every UCC build, because it is the comparison against
  hand-written UCCSD that validated the UCC route (it matches exactly), and
  it feeds `uccsd(t)`.
- **`ccsdt_gen` is not the same as `ccsdt`.** `ccsdt` runs the hand-written
  solver; `ccsdt_gen` runs the generated one, which produces *spatial*
  amplitudes and can therefore write a `.ccamp` seed that a later rank-4 run
  warm-starts from.

**Validation.** `uccsdtq` reproduces the in-tree FCI energy to all ten digits on an
open-shell system (B/STO-3G) — the strongest single result on the generated path,
because CCSDTQ is exact there for a structural reason (T5 is unreachable in the
basis), not because the system is small.

### Build flags that change what CC you get

| flag | default | effect |
|---|---|---|
| `PLANCK_CC_MAXORDER` | `3` | highest rank emitted (2–6); spatial RCC is always mandatory (B6, `docs/CC_GENERATOR_MODES.md`) |
| `PLANCK_CC_ARBITRARY_LOWER_RANKS` | `OFF` | also emit rank 3 in arbitrary-order form, enabling `ccsdt_gen` (rank 2 is always emitted for `ccsd(t)`) |
| `PLANCK_CC_UCC` | `OFF` | also emit the unrestricted (open-shell) kernels |
| `PLANCK_CC_DRESS_OPERATORS` | `OFF` | enable the **derived dressing route** (`--dressing derived`) on arbitrary-order T kernels (always on for rank-2 `ccsd(t)` and Λ/density) |
| `PLANCK_CC_OMP_COLLAPSE` | `3` | OpenMP `collapse(N)` depth for generated residual and builder nests |

A case that needs a non-default flag **skips** in the regression runner rather
than failing, and the skip names the flag.

### How `ccgen`'s derived dressing route works

Generated CC residuals can be emitted either flat (`--dressing none`) or through
`ccgen`'s **derived dressing route** (`-DPLANCK_CC_DRESS_OPERATORS=ON`,
`python/ccgen/optimization/factorize.py` + `operator_identity.py`). Unlike the
retired hand-seeded Stanton–Gauss recognition route (which failed to compose
with spin adaptation and is rejected by B6; `docs/CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`),
derived dressing runs **after** spin adaptation (spatial RCC) or spin-block
splitting (UCC) and applies three exact rewrites:

1. **Binary-subtree operator derivation + transpose merging** (`factorize_equations`):
   finds minimum-FLOP binary contraction trees in the adapted basis, hoists
   reused sub-contractions into named builders (`build_W_*`), and merges
   transpose-equivalent builders onto one shared tensor.
2. **Distributive common-operand merging** (`merge_operand_reads`): factors
   sums sharing an identical outer operand read
   \(\sum_n c_n A(P)\,R_n \to A(P)\,Y\) with \(Y = \sum_n c_n R_n\). On rank-2
   doubles (`t2`, `v`) this collapses 31 \(o^3 v^3\) contractions into 6 and forms
   \(\tau = t_2 + t_1 t_1\) automatically; on rank ≥ 3 (`t3` using exact `AAB`
   pair-swap symmetry, `t4`, UCC `t3_*`) and Λ-CC (`l2`, `l1`), it cuts FLOPs
   by up to 2.71× on RCCSDT, 2.15× on UCCSDT, and 1.27×–1.50× on Λ-CCSD
   (`docs/CCGEN_DRESSING_RESEARCH_SCOPE.md`).
3. **Factored builder bodies + GEMM/BLAS lowering**: each builder is emitted as
   its own contraction tree (`factor_builder_bodies=True`), large contractions
   lower to `cc_gemm_contract` backed by `PLANCK_EIGEN_BLAS=ON`, and the whole
   TU is split into parallel compilation shards (`planck_cc_generated`).

All paths live under `src/post_hf/cc/`. The shared setup pieces are
intentionally kept separate from the actual solver loops:

- `common.*` builds a validated canonical RHF occupied/virtual partition
- `common.*` also builds the canonical UHF alpha/beta reference used by the
  unrestricted determinant-space solvers
- `mo_blocks.*` transforms AO ERIs into the MO blocks reused by the CC code
- `amplitudes.*` owns the explicit tensor containers and orbital-energy
  denominators
- `diis.*` mirrors the SCF DIIS helper, but for flattened CC amplitude vectors
- `determinant_space.*` contains the shared small-system backend used by
  `RCCSDT` (determinant path), `UCCSD`, and `UCCSDT`
- `tensor_backend.*` contains RCCSDT backend routing and the tensor iteration
  driver for systems beyond the determinant-space prototype limit
- `tensor_backend_state.*` owns the tensor RCCSDT state-building helpers
- `tensor_optimized.*` declares the `TensorOptimized` RCCSDT entry point;
  its body (`run_tensor_optimized_rccsdt`, in `tensor_backend.cpp`) sets the
  generated rank to 3 and hands off to `run_rccgen`, the arbitrary-order
  harness. The older warm-start route that ran generated triples inside the
  tensor solver converged to a wrong fixed point and has been removed
- `solver_arbitrary.*` and the `generated_...` translation units support
  generated arbitrary-order restricted tensor kernels such as RCCSDTQ

### RCCSD

Planck's original `RCCSD` solver in `src/post_hf/cc/ccsd.cpp` uses the
standard coupled-cluster ansatz

\[
|\Psi\rangle = e^{T} |\Phi_0\rangle,
\qquad
T = T_1 + T_2
\]

with a canonical RHF determinant \(|\Phi_0\rangle\) as the reference. In the
spin-orbital implementation used here,

\[
T_1 = \sum_{ia} t_i^a a_a^\dagger a_i,
\qquad
T_2 = \frac{1}{4}\sum_{ijab} t_{ij}^{ab}
a_a^\dagger a_b^\dagger a_j a_i
\]

and the working equations come from the similarity-transformed Schrödinger
equation

\[
\bar H |\Phi_0\rangle = E |\Phi_0\rangle,
\qquad
\bar H = e^{-T} H e^T .
\]

#### The BCH Expansion

The operator \(\bar H = e^{-T} H e^T\) is the central object in all
coupled-cluster theory. Computing it directly from the matrix exponentials
is impractical, but the **Baker-Campbell-Hausdorff (BCH)** identity reduces
it to a finite commutator series:

\[
e^{-T} H e^T
= H
+ [H, T]
+ \frac{1}{2!}[[H, T], T]
+ \frac{1}{3!}[[[H, T], T], T]
+ \frac{1}{4!}[[[[H, T], T], T], T]
+ \cdots
\]

For the electronic Hamiltonian — which contains at most two-body operators —
this series **terminates exactly at the fourth commutator**. The reason is that
each commutator \([H, T_n]\) raises the particle rank of the resulting operator
by at most \(n-1\), and a four-body operator commuted with any excitation
operator yields zero on a finite determinant space. This is the key property
that makes coupled-cluster theory computationally tractable: no approximation
is needed to truncate the BCH expansion.

In practice the BCH series is not evaluated commutator by commutator. Instead,
one collects all terms at each excitation rank and organizes them into
**effective intermediates** — dressed one- and two-body operators that absorb
the contributions from lower-rank cluster amplitudes. The familiar CCSD
intermediates \(F_{ae}\), \(F_{mi}\), \(W_{mnij}\), \(W_{abef}\), \(W_{mbej}\)
are exactly these: each one represents a specific subset of BCH commutator
terms, grouped so that the residual equations look like a small number of
tensor contractions rather than dozens of individual diagrams.

A concrete example is the dressed virtual-virtual block \(F_{ae}\):

\[
F_{ae} = f_{ae}(1 - \delta_{ae})
+ \sum_f t_i^f \langle ai || fe \rangle f_{ie}
- \frac{1}{2} \sum_{mn\bar f} t_{mn}^{a\bar f} \langle mn || e\bar f \rangle + \ldots
\]

The first term is the bare Fock element, and the remaining terms are
contributions from \([H, T_1]\), \([H, T_2]\), and \([[H, T_1], T_1]\) that
project onto the virtual-virtual sector. By computing \(F_{ae}\) once per
iteration, all subsequent contractions involving the virtual-virtual block see
the already-dressed result.

The **truncation of T** — keeping only \(T_1 + T_2\) (CCSD) or
\(T_1 + T_2 + T_3\) (CCSDT) — is a separate approximation from the BCH
truncation. Within the chosen excitation rank, the BCH series is still
evaluated exactly to fourth order. The quality of the result depends on how
many excitation levels are included in T, not on any truncation of the BCH
expansion itself.

Projecting onto the reference, singles, and doubles spaces gives the energy
equation and the amplitude residual equations:

\[
E_{\mathrm{corr}} = \langle \Phi_0 | \bar H | \Phi_0 \rangle
\]

\[
R_i^a = \langle \Phi_i^a | \bar H | \Phi_0 \rangle = 0
\]

\[
R_{ij}^{ab} =
\langle \Phi_{ij}^{ab} | \bar H | \Phi_0 \rangle = 0 .
\]

For the spin-orbital `RCCSD` code, the correlation energy is evaluated in the
usual antisymmetrized form

\[
E_{\mathrm{corr}} =
\sum_{ia} f_i^a t_i^a +
\frac{1}{4}\sum_{ijab} \langle ij || ab \rangle t_{ij}^{ab} +
\frac{1}{2}\sum_{ijab} \langle ij || ab \rangle t_i^a t_j^b .
\]

The code first expands the RHF spatial-orbital integrals into explicit
antisymmetrized spin-orbital blocks and then forms the standard disconnected
combinations

\[
\tau_{ij}^{ab} = t_{ij}^{ab} + t_i^a t_j^b - t_i^b t_j^a
\]

\[
\tilde\tau_{ij}^{ab} =
t_{ij}^{ab} + \frac{1}{2}\left(t_i^a t_j^b - t_i^b t_j^a\right).
\]

These two tensors appear everywhere in CCSD because they are the cleanest way
to package disconnected singles-singles pieces together with the genuine
doubles amplitudes.

The residual equations are then organized around the usual effective
one- and two-body intermediates:

\[
F_{ae}, \; F_{mi}, \; F_{me}, \; W_{mnij}, \; W_{abef}, \; W_{mbej}
\]

These are the usual **CCSD intermediates**: compact tensors that collect many
repeated contraction patterns so the residual equations can be written in a
cleaner and faster form. The \(F\)-type objects behave like dressed one-body
Fock blocks in the occupied/virtual partition:
\(F_{ae}\) is a dressed virtual-virtual block,
\(F_{mi}\) is a dressed occupied-occupied block, and
\(F_{me}\) is the occupied-virtual coupling block that feeds terms mixing
singles and doubles. The \(W\)-type objects are dressed two-body interaction
blocks:
\(W_{mnij}\) is the occupied-occupied-occupied-occupied interaction,
\(W_{abef}\) is the virtual-virtual-virtual-virtual interaction, and
\(W_{mbej}\) is the mixed occupied-virtual-virtual-occupied block.

In compact spin-orbital notation, the main intermediate definitions are

\[
F_{me} = f_{me} + \sum_{nf} t_n^f \langle mn || ef \rangle
\]

\[
F_{ae} = (1-\delta_{ae}) f_{ae}
- \frac{1}{2}\sum_m f_{me} t_m^a
+ \sum_{mf} t_m^f \langle ma || ef \rangle
- \frac{1}{2}\sum_{mnf} \tilde\tau_{mn}^{af} \langle mn || ef \rangle
\]

\[
F_{mi} = (1-\delta_{mi}) f_{mi}
+ \frac{1}{2}\sum_e f_{me} t_i^e
+ \sum_{ne} t_n^e \langle mn || ie \rangle
+ \frac{1}{2}\sum_{nef} \tilde\tau_{in}^{ef} \langle mn || ef \rangle
\]

\[
W_{mnij} =
\langle mn || ij \rangle
+ P(ij)\sum_e t_j^e \langle mn || ie \rangle
+ \frac{1}{4}\sum_{ef} \tau_{ij}^{ef} \langle mn || ef \rangle
\]

\[
W_{abef} =
\langle ab || ef \rangle
- P(ab)\sum_m t_m^b \langle am || ef \rangle
+ \frac{1}{4}\sum_{mn} \tau_{mn}^{ab} \langle mn || ef \rangle
\]

\[
W_{mbej} =
\langle mb || ej \rangle
+ \sum_f t_j^f \langle mb || ef \rangle
- \sum_n t_n^b \langle mn || ej \rangle
- \sum_{nf}\left(\frac{1}{2}t_{jn}^{fb} + t_j^f t_n^b\right)
\langle mn || ef \rangle .
\]

The singles residual can then be read as a sum of physically meaningful
families:

\[
R_i^a =
f_{ia}
+ \sum_e t_i^e F_{ae}
- \sum_m t_m^a F_{mi}
+ \sum_{me} t_{im}^{ae} F_{me}
- \sum_{nf} t_n^a f_i^f
- \frac{1}{2}\sum_{mne} t_{mn}^{ae} \langle mn || ei \rangle
+ \frac{1}{2}\sum_{mef} t_{im}^{ef} \langle ma || ef \rangle .
\]

The doubles residual is longer, so the code builds it as a sum of blocks
rather than writing one giant formula inline. Its grouped form is

\[
R_{ij}^{ab} =
\langle ij || ab \rangle
+ P(ab)\sum_e t_{ij}^{ae}\Big(F_{be} - \frac{1}{2}\sum_m t_m^b F_{me}\Big)
- P(ij)\sum_m t_{im}^{ab}\Big(F_{mj} + \frac{1}{2}\sum_e t_j^e F_{me}\Big)
+ \frac{1}{2}\sum_{mn}\tau_{mn}^{ab} W_{mnij}
+ \frac{1}{2}\sum_{ef}\tau_{ij}^{ef} W_{abef}
+ P(ij)P(ab)\sum_{me} t_{im}^{ae} W_{mbej}
\]

plus the explicit mixed one-body terms that are easy to lose if the derivation
is translated carelessly:

\[
- P(ab)\sum_{m} t_i^a t_m^b f_{mj}
+ P(ij)\sum_{e} t_i^a t_j^e f_{be}
\]

\[
+ P(ij)P(ab)\sum_{me} t_i^e \langle ma || bj \rangle t_m^b
\]

together with the explicit singles-doubles contractions built from the
`ovvv` and `ooov` blocks.

These appear in practice in the code as the explicit `t1 * ovvv`,
`t1 * ooov`, and antisymmetrized `t1 * t1 * ovov` corrections in the doubles
residual. These were important enough to show up in regression testing: if
they are omitted or indexed with the wrong antisymmetry, the solver can still
look stable while converging to the wrong CCSD energy.

#### Case study: the \(F_{me}\) terms that vanish "by Brillouin"

Until 2026-11, `build_residuals` used bare \(F_{be}\) and \(F_{mj}\) in the
doubles residual and dropped the two \(\frac{1}{2} t\,F_{me}\) corrections
above. The argument for dropping them sounds right: canonical RHF has
\(f_{ia} = 0\), so "\(F_{me}\) is zero". It is not.
\(F_{me} = f_{me} + \sum_{nf} t_n^f \langle mn||ef\rangle\), and the second term
is nonzero as soon as \(T_1\) is. The lost contribution is
\(O(t_1^2 t_2)\): tiny on small molecules and growing with system size.

| system | Planck − PySCF \(E_\text{corr}\) before the fix |
|---|---|
| water/STO-3G (spherical) | 6.2e-7 |
| water/6-31G | 5.4e-7 |
| Be/6-31G\* | 1.4e-6 |
| HI/def2-SVP (ECP) | 7.4e-8 |
| HBr/def2-SVP | 1.1e-6 |

With the terms restored, every case matches PySCF in every printed digit, and
water/6-31G converges in 15 iterations instead of 22.

Two lessons:
- **The regression gates could not catch it, because they were pinned to
  Planck's own output.** Two committed CCSD cases had been "agreeing" with the
  bug at 1e-9. A pinned number guards against change, not against error. Pin
  to an independent code whenever one exists.
- **A control with the suspected cause removed moves the search.** The gap
  was found on HI with an ECP, and the ECP was the obvious suspect. The
  all-electron control HBr was *worse*, which ruled the ECP out at once and
  pointed at the CC equations.

So the `RCCSD` update pattern is:

1. build \(\tau\) and \(\tilde\tau\)
2. build `Fae`, `Fmi`, `Fme`, `Wmnij`, `Wabef`, `Wmbej`
3. form \(R_1\) and \(R_2\)
4. divide by the diagonal denominators
5. accelerate with DIIS

That is exactly the organization used in `src/post_hf/cc/ccsd.cpp`: the code
looks like the textbook derivation because almost all of the algebra has been
pushed into named intermediates.

### Worked Example: a Singles-Residual Term

For the singles residual \(R_i^a\), one standard contribution is

\[
\sum_e t_i^e F_{ae}
\]

This term says: take the current single excitation from occupied orbital \(i\)
into every intermediate virtual orbital \(e\), then couple it through the
dressed virtual-virtual block \(F_{ae}\) to update the target residual
component \(R_i^a\). In other words, \(F_{ae}\) plays the role of an effective
virtual-space Fock matrix after the interaction with the current cluster
amplitudes has been folded in.

In Planck's `RCCSD` implementation this appears almost verbatim in the residual
builder:

```cpp
for (int e = 0; e < nv; ++e)
    value += amps.t1(i, e) * ints.fae(a, e);
```

Viewed as a contraction, this term is simpler than the mixed doubles example:
the singles amplitude and the dressed virtual-space block meet on the shared
virtual index \(e\), leaving the external occupied/virtual labels \(i,a\) of
the target residual \(R_i^a\). In text form:

```text
t(i,e)   ×   F(a,e)   -- sum over e -->   R(i,a)
  |              |
 occupied i   virtual a survives
```

The point of the intermediate is visible here. Without `ints.fae(a,e)`, this
line would have to expand back into several nested sums over occupied and
virtual indices every time the singles residual is formed. By hiding that work
inside `build_intermediates`, the residual code reads like the compact
equations shown in a CCSD derivation.

### Worked Example: a Doubles-Residual Term with \(W_{mbej}\)

One common family of doubles-residual contributions is built from the mixed
intermediate \(W_{mbej}\). A representative term is

\[
\sum_{me} t_{im}^{ae} W_{mbej}
\]

Here the current doubles amplitude \(t_{im}^{ae}\) says “excite electrons from
\(i,m\) into \(a,e\),” while \(W_{mbej}\) supplies the dressed interaction that
couples that intermediate excitation into the target residual component
\(R_{ij}^{ab}\). The mixed index pattern is the key idea:

- \(m,j\) are occupied indices
- \(b,e\) are virtual indices
- so \(W_{mbej}\) mediates an interaction that simultaneously touches one
  occupied line and one virtual line on each side of the contraction

In Planck this appears in the doubles residual builder as:

In Planck (`src/post_hf/cc/ccsd.cpp`), the contraction over \((m, e)\) is
evaluated as a single matrix product (`RowMat C1 = A_mat * W_mat`, reshaping
\(t_{im}^{ae}\) to `(no*nv) × (no*nv)` and \(W_{mbej}\) to `(no*nv) × (no*nv)`):

```cpp
// C1(ia, jb) = sum_{m,e} t2(i, m, a, e) * wmbej(m, b, e, j)
RowMat C1 = A_mat * W_mat;
```

An easy way to read this contraction is as a “shared-index handshake” between
the doubles amplitude and the dressed interaction block:

```text
t(i,m,a,e)   ×   W(m,b,e,j)   -- sum over m,e -->   R(i,j,a,b)
    |   |          |   |
    m   e are contracted indices
    i,a,j,b survive as the external residual labels
```

The two tensors meet on the contracted indices \(m\) and \(e\). What survives
after summing over those shared indices are the external labels \(i,j,a,b\),
which are exactly the indices of the target doubles residual element
\(R_{ij}^{ab}\).

The surrounding code then adds all four antisymmetrized permutation partners
from `C1` so the final residual has the proper antisymmetry under
\(i \leftrightarrow j\) and \(a \leftrightarrow b\):

```cpp
out.r2(i, j, a, b) += C1(ia, jb) - C1(ib, ja) - C1(ja, ib) + C1(jb, ia);
```

This is exactly the sort of place where an intermediate pays off: without
`W_{mbej}`, each of these lines would expand into a much larger expression with
bare ERIs, singles amplitudes, and doubles amplitudes nested inside the same
loop. By naming that dressed interaction once, the residual code stays close to
the structure of the CCSD equations rather than collapsing into unreadable
index algebra.

The update pattern is:

1. build disconnected \(\tau\)-type tensors
2. build one- and two-body intermediates
3. form the singles and doubles residuals
4. apply diagonal Jacobi updates using canonical orbital denominators
5. accelerate convergence with amplitude DIIS

This keeps the mapping between textbook equations and source code visible in
`src/post_hf/cc/ccsd.cpp`.

### RCCSDT Backend Selection

`run_rccsdt` in `src/post_hf/cc/ccsdt.cpp` does not commit to a single solver
strategy. Instead it calls `choose_rccsdt_backend(reference)` which inspects
the system size and returns a value from the `RCCSDTBackend` enum:

```cpp
enum class RCCSDTBackend
{
    DeterminantPrototype, // small systems: determinant-space teaching solver
    TensorProduction,     // larger systems: staged tensor contractions
    TensorOptimized       // the ccgen-GENERATED kernels, via the arbitrary-order harness
};
```

In a default build, `choose_rccsdt_backend` returns `DeterminantPrototype`
(at most 12 spin orbitals and 1200 determinants) or `TensorProduction` based on
system size. `TensorOptimized` is reached in two ways: through the
`rccsdt_backend optimized` in `%begin_scf` (handled in
`run_rccsdt`), or unconditionally in a build configured with
`-DPLANCK_CC_DRESS_OPERATORS=ON`. Dressing rewrites only the generated kernel,
so that build always routes there rather than reporting numbers from
hand-written code the flag never touched.

**`TensorOptimized` is not a developer scratch path** — it routes the
ccgen-generated rank-3 kernels through the arbitrary-order harness (the
representation they are emitted for), and it is gated end to end by
`lih_rccsdt_generated_sto3g` and `ch4_rccsdt_generated_sto3g`, matching the
hand-written path to all ten digits. It is opt-in because it needs
`-DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON` at build time, not because it is
experimental.

**One routing constraint that costs people time:** under `rccsdt_backend auto`,
`choose_rccsdt_backend` routes cases with `nso <= 12 && ndet <= 1200` straight
to the determinant prototype, skipping the tensor solver entirely. On
`TensorProduction`, `choose_determinant_backstop` (`nso <= 16 && ndet <= 10000`)
runs up to 8 staged tensor iterations (`run_staged_tensor_triples_iterations`)
before handing off to `solve_determinant_cc`. By contrast, `rccsdt_backend
optimized` calls `run_tensor_optimized_rccsdt` → `run_rccgen` directly and
never consults `choose_determinant_backstop` (which is why
`lih_rccsdt_generated_sto3g`, with `nso = 12`, exercises the generated tensor
kernels). For clean benchmarks of the hand-written `TensorProduction` solver,
use `nso > 16 || ndet > 10000` (e.g. CH4/STO-3G).

If the backend is `TensorProduction`, `run_rccsdt` delegates to
`run_tensor_rccsdt` in `tensor_backend.*`. If the override selects
`TensorOptimized`, it delegates to `run_tensor_optimized_rccsdt`. Otherwise it
falls through to the determinant-space prototype described below.

`run_tensor_rccsdt` is itself a staged pipeline:

1. **Tensor RCCSD warm-start** — converges T1/T2 in the spin-orbital basis.
2. **Restricted tensor RCCSDT solve** — rewrites the larger-system branch in
   restricted spatial-orbital form and follows the standard dressed-intermediate
   layout for restricted CCSDT.
3. **Determinant backstop for moderate cases** — a second size check runs via
   `choose_determinant_backstop` (current limits: nso ≤ 16,
   `C(nso, nelec)` ≤ 10000). If the system fits, `solve_determinant_cc` is
   called with `max_rank=3` and warm-started from the tensor amplitudes above.
   This gives a hybrid path for medium teaching-sized systems while still
   keeping a pure tensor path available for larger systems beyond the
   determinant limit.

Water/STO-3G (nso=14, ndet=C(14,10)=1001) illustrates this: it exceeds the
routing threshold (nso=14 > 12) so `choose_rccsdt_backend` selects
`TensorProduction`, but it fits the backstop window (14 ≤ 16, 1001 ≤ 10000),
so the final convergence can be cross-checked through the determinant solver,
warm-started from the tensor stages. `BH3/STO-3G` (nso=16, ndet=12870) is the
smallest teaching input that lies beyond the determinant backstop and must
therefore converge on the pure restricted tensor `RCCSDT` path. Among the
registered regression cases, `ch4_rccsdt_sto3g` (nso=18, ndet=43758) is the one
that does.

### RCCSDT Equations

For triples, the cluster operator is extended to

\[
T = T_1 + T_2 + T_3
\]

with

\[
T_3 = \frac{1}{36}\sum_{ijkabc} t_{ijk}^{abc}
a_a^\dagger a_b^\dagger a_c^\dagger a_k a_j a_i .
\]

The equations are still the projected similarity-transformed Schrödinger
equation,

\[
\bar H |\Phi_0\rangle = E |\Phi_0\rangle,
\qquad
\bar H = e^{-T}He^T,
\]

but the projection space now includes triples:

\[
R_i^a = \langle \Phi_i^a | \bar H | \Phi_0 \rangle = 0,
\quad
R_{ij}^{ab} = \langle \Phi_{ij}^{ab} | \bar H | \Phi_0 \rangle = 0,
\quad
R_{ijk}^{abc} = \langle \Phi_{ijk}^{abc} | \bar H | \Phi_0 \rangle = 0.
\]

For large systems, Planck's tensor `RCCSDT` path does **not** continue in the
spin-orbital language of the original `RCCSD` solver. Instead it switches to a
restricted spatial-orbital formulation. The reason is that a spin-orbital CCSDT
implementation with \(O(N^8)\) triples contractions carries a large prefactor
from explicit spin-index loops. In the restricted formulation the spin summations
are carried out analytically once, reducing the effective prefactor while
preserving the full correlation content. The price is a more complex permutation
algebra — the spatial triples amplitudes satisfy a permutation symmetry that is
richer than simple antisymmetry — but that extra bookkeeping is handled once
in the residual equations rather than in every loop.

The tensor `RCCSDT` equations are easiest to understand in four layers.

#### 1. T1-dressed Fock and ERIs

The BCH expansion \(e^{-T}He^T\) mixes all cluster operators together. When T1
is non-zero it rotates the occupied and virtual spaces, so every T2 or T3
contraction effectively sees a different one-body field. Rather than carrying
T1-dependent correction terms through every T2 and T3 residual separately,
the restricted solver absorbs T1 once into **T1-dressed** one- and two-body
tensors:

\[
F \;\longrightarrow\; F[t_1],
\qquad
(pq|rs) \;\longrightarrow\; (pq|rs)[t_1].
\]

Concretely, the dressing contracts the current singles amplitudes into the
occupied and virtual lines of the Fock matrix and the four-index ERI tensor.
The dressed virtual-virtual block, for instance, acquires corrections of the form

\[
F_{ae}[t_1] = F_{ae}
- \sum_m t_m^a F_{me}
+ \sum_{mf} t_m^f (am||ef)
+ \ldots
\]

while the occupied-occupied and mixed blocks are dressed analogously. After this
step the T2 and T3 residuals can be written entirely in terms of \(F[t_1]\) and
\((pq|rs)[t_1]\) without carrying explicit T1 prefactors inside every
contraction loop. In `tensor_backend.cpp` the dressing is rebuilt at the start
of each iteration before any higher-rank residuals are evaluated.

#### 2. Singles and doubles residuals with triples feedback

Moving from CCSD to CCSDT introduces new commutator terms in the BCH expansion:
\([[H,T_3]]\) and \([[[H,T_2],T_3]]\) each project non-trivially onto the
singles and doubles excitation spaces. The result is a clean additive structure:

\[
R_1 = R_1^{\mathrm{CCSD}} + R_1[T_3],
\qquad
R_2 = R_2^{\mathrm{CCSD}} + R_2[T_3].
\]

The CCSD-like pieces are exactly the same dressed restricted intermediates
\(F_{oo}\), \(F_{vv}\), \(W_{oooo}\), \(W_{ovvo}\), \(W_{ovov}\) built in the
RCCSD solver — nothing changes there. Only the additive triples corrections are
new.

The singles correction \(R_1[T_3]\) arises by contracting three of the six
T3 indices against a dressed two-body block, leaving the two external
singles residual indices:

\[
R_1[T_3] \sim
\sum_{jkbc} \bar g_{jk}^{bc}\, P_3^{422}\!\left(t_{kij}^{cab}\right).
\]

Here \(\bar g_{jk}^{bc}\) is the dressed antisymmetrized two-electron integral
in the mixed occupied-virtual block, and the permutation operator
\(P_3^{422}\) encodes the specific symmetrization required to maintain
the correct antisymmetry of the residual.

The doubles correction \(R_2[T_3]\) has three families, each corresponding
to a different way the triples amplitude can feed into the doubly-excited
projection space:

\[
R_2[T_3] \sim
\sum_{kc} \bar f_k^c\, P_3^{201}\!\left(t_{kij}^{cab}\right)
+ \sum_{kcd} \bar g_{bk}^{cd}\, P_3^{201}\!\left(t_{kij}^{dac}\right)
- \sum_{klc} \bar g_{kl}^{jc}\, P_3^{201}\!\left(t_{lik}^{cab}\right).
\]

The first term contracts T3 against a dressed one-body (Fock) element,
the second against the dressed virtual-virtual-virtual-occupied block, and
the third against the dressed occupied-occupied-occupied-virtual block.
Each represents a different mechanism by which a triple excitation dresses
down into the doubles space.

The key structural point is that `R1` and `R2` are never rebuilt from scratch
once T3 is introduced: the CCSD residuals remain identical, and T3 enters
only through well-defined additive terms that can be computed and added
independently.

#### 3. Triples intermediates and the raw R3 equation

The triples residual \(R_3 = \langle \Phi_{ijk}^{abc} | \bar H | \Phi_0 \rangle\)
is the projection of the similarity-transformed Hamiltonian onto the
triply-excited space. Expanding \(\bar H\) via BCH and collecting terms by
how many cluster operators they involve, one arrives at a residual built from
eight types of dressed intermediate:

\[
W_{vooo},\;
W_{vvvo},\;
W_{ovvo},\;
W_{ovov},\;
W_{oooo},\;
W_{vvvv},\;
F_{oo},\;
F_{vv}.
\]

Each intermediate absorbs a specific family of T1- and T2-dressed contractions
from the full BCH expansion, so that the raw triples residual reduces to:

\[
R_3 =
W_{vvvo} T_2
- W_{vooo} T_2
+ \frac{1}{2} F_{vv} T_3
- \frac{1}{2} F_{oo} T_3
+ \frac{1}{4} W_{ovvo} T_3
- \frac{1}{2} W_{ovov} T_3
+ \frac{1}{2} W_{oooo} T_3
+ \frac{1}{2} W_{vvvv} T_3 .
\]

Each block family has a distinct physical role:

- **\(W_{vvvo}\) and \(W_{vooo}\)** are the *source terms*. They couple T2 into
  R3, meaning they convert a double excitation into a triple excitation via
  the dressed two-electron interaction. Without these terms T3 would have no
  source and would remain zero; these are what "drive" the triples amplitudes
  to become non-zero.

- **\(F_{vv}\) and \(F_{oo}\)** are the dressed one-body blocks — the
  virtual-virtual and occupied-occupied parts of the T1-dressed Fock matrix.
  They propagate T3 through single-index contractions, playing the same role
  here that \(F_{ae}\) and \(F_{mi}\) play in the CCSD singles and doubles
  residuals.

- **\(W_{ovvo}\) and \(W_{ovov}\)** are mixed occupied-virtual two-body
  blocks. They mediate interactions that exchange one occupied and one virtual
  line simultaneously — the analogue of \(W_{mbej}\) in CCSD, now applied to
  the triples amplitude.

- **\(W_{oooo}\) and \(W_{vvvv}\)** are the pure occupied-occupied and
  virtual-virtual two-body blocks. They propagate T3 by coupling pairs of
  occupied or virtual lines, accounting for the ladder-diagram contributions
  to the triples.

The structure mirrors the CCSD residual pattern: source terms generate the
new excitation rank from the rank below, and the remaining terms dress and
couple the amplitude self-consistently. This is the core CCSDT equation.

#### 4. Restricted triples restoration and update

The raw `R3` computed in the previous step is **not** applied directly as an
amplitude update. The reason is a subtle point about permutation symmetry in
the restricted (spatial-orbital) formalism.

In a spin-orbital basis the triples amplitude \(t_{ijk}^{abc}\) is a component
of a fully antisymmetric tensor: swapping any two occupied indices changes the
sign, and swapping any two virtual indices changes the sign. These are the
only symmetries, and they come for free from the antisymmetry of the
excitation operator.

In the restricted spatial-orbital formalism the spin degrees of freedom are
analytically integrated out. The spin summation mixes permutations of occupied
and virtual indices in a specific way that produces a more complex permutation
structure. Concretely, the spatial triples amplitude satisfies relations of the
form

\[
t_{ijk}^{abc} = t_{jik}^{bac} = t_{kji}^{cba} = \ldots
\]

where the symmetry simultaneously permutes occupied *and* virtual indices. This
is not the same as independent antisymmetry in each sector. If the amplitude
tensor is forced into a simple antisymmetric manifold — treating each sector
independently — the result violates the spin-summation constraint and the
correlation energy is wrong.

The restoration procedure enforces the correct restricted permutation structure
after each residual update:

1. Build the raw full-form residual from the dressed contractions.
2. Apply the simultaneous occupied/virtual permutation operator \(P_3\) to
   symmetrize the residual: for each triple \((i,j,k)\) and \((a,b,c)\) add
   the five remaining permutations of occupied indices paired with the
   corresponding permutations of virtual indices, with appropriate signs.
3. Apply the **spin-summation correction**: analytically summing over the two
   spin states of each electron introduces additional cross-sector terms.
   Specifically, in the restricted formalism the spin-free residual element
   \(R_{ijk}^{abc}\) receives contributions not only from the diagonal spin
   channel \((\alpha\alpha\alpha)\) but also from the mixed
   \((\alpha\alpha\beta)\) and permuted channels. After spin integration,
   these sum to a correction of the form
   \[
   R_{ijk}^{abc} \;\leftarrow\; R_{ijk}^{abc}
   + R_{ikj}^{acb} + R_{jik}^{bac} + R_{jki}^{bca}
   + R_{kij}^{cab} + R_{kji}^{cba},
   \]
   which symmetrizes the residual over all joint permutations of occupied and
   virtual indices simultaneously. This is the operation that converts the raw
   spatial residual into a tensor that is consistent with the restricted
   spin-summed amplitude.
4. Zero out components with two identical occupied or virtual indices (these
   vanish in the antisymmetric spin-orbital basis but may appear as numerical
   noise in the spatial formulation).
5. Divide by the diagonal triples denominator and apply the Jacobi update.

The diagonal denominator is

\[
D_{ijk}^{abc} =
\varepsilon_i + \varepsilon_j + \varepsilon_k
- \varepsilon_a - \varepsilon_b - \varepsilon_c ,
\]

and the Jacobi-style update is

\[
t_{ijk}^{abc} \leftarrow
t_{ijk}^{abc} + \omega \frac{R_{ijk}^{abc}}{D_{ijk}^{abc}}
\]

with damping factor \(\omega\), followed by full-vector DIIS acceleration.

This restoration step is not optional. The spin-summed spatial amplitudes live
in a specific subspace of all sixth-rank tensors, and the residual contractions
alone do not guarantee that the updated amplitudes stay in that subspace.
Skipping the restoration — for instance, by projecting T3 onto a simpler
fully-antisymmetric manifold — introduces a systematic error into every
subsequent iteration. The error compounds because the next residual is
computed from an amplitude that already violates the symmetry constraint, which
produces a new residual that violates it further. The result is convergence to
an energy that is not the restricted CCSDT answer, even though the iterations
may appear numerically stable.

### Tensor Production Backend (`tensor_backend.*`)

`tensor_backend.*` is the production-quality `RCCSDT` path. Its key types are:

**`RCCReference`** — extends `RHFReference` with explicit MO-basis
Fock diagonal blocks `f_oo`, `f_ov`, `f_vv`. These avoid re-extracting Fock
matrix elements inside tight contraction loops. Its unrestricted sibling,
`UCCReference`, holds the four spin-resolved orbital counts and the per-spin
Fock blocks instead; a generated kernel takes the one its family reads.

**`TensorCCBlockCache`** — unlike the teaching `MOBlockCache` (which stores the
full `(pq|rs)` spatial tensor), this cache stores only the seven integral blocks
that tensor CCSDT actually needs: `oooo`, `ooov`, `oovv`, `ovov`, `ovvo`,
`ovvv`, `vvvv`. Each block is a `Tensor4D` with the same chemists' notation as
the teaching cache. The struct also carries a `memory_report` vector and a
`total_bytes` field so the driver can print a pre-flight allocation summary via
`format_tensor_memory_summary`.

**`TensorTriplesWorkspace`** — holds the `RCCSDTAmplitudes` (`t1`, `t2`, `t3`)
and the triples residual tensor `r3` (`Tensor6D`). Allocated lazily via
`allocate_dense_triples_workspace` so systems that never reach the triples
update never pay the \(O(o^3 v^3)\) memory.

**`TensorRCCSDTState`** — top-level state object that bundles the reference,
block cache, denominators, and the triples workspace. Also records
`warm_start_correlation_energy` and `warm_start_iterations` so the driver can
report how much of the iteration was seeded from a previous CCSD run.

The overall tensor backend workflow is:

```text
build_canonical_rhf_cc_reference()   -> RCCReference
build_tensor_cc_block_cache()        -> TensorCCBlockCache (prints memory report)
allocate_dense_triples_workspace()   -> TensorTriplesWorkspace
iterate CCSD T1/T2 (warm-start)
  -> t1, t2 amplitudes
build restricted dressed system
  -> F[t1], ERIs[t1]
build R1/R2 with T3 feedback
build R3 from dressed triples intermediates
restore restricted T3 structure
update T1/T2/T3 + DIIS
  -> converged E_RCCSDT
```

### Warm-Start from Tensor Amplitudes

The determinant-space backend (see below) accepts an optional
`DeterminantCCSpinOrbitalSeed` pointer:

```cpp
struct DeterminantCCSpinOrbitalSeed
{
    const Tensor2D *t1 = nullptr;
    const Tensor4D *t2 = nullptr;
    const Tensor6D *t3 = nullptr;
};
```

When the tensor backend has converged `t1`/`t2` amplitudes and wants to
cross-check a result with the determinant solver, it can pass those amplitudes
as the initial guess rather than starting from zero. This is the mechanism that
lets the hybrid moderate-size path warm-start the determinant solver.

### Determinant-Space CC Prototypes

The present `UCCSD` and `UCCSDT` paths, and the small-system `RCCSDT`
determinant path, make a different tradeoff from tensor-based solvers. A full
tensor-contraction implementation for all of these methods would be much harder
to explain, test, and maintain in a teaching codebase, so Planck uses a shared
**determinant-space prototype** backend for these cases.

For the restricted path the reference determinant is the canonical RHF one.
For the unrestricted paths the reference determinant is built from the separate
alpha and beta UHF occupied spaces, but the subsequent solver logic is the
same: once the code has assembled a spin-orbital Hamiltonian, the projection
onto the CC excitation manifold no longer cares whether those spin orbitals
came from one shared RHF MO set or from separate UHF alpha/beta MO sets.

The common workflow is:

1. build the spin-orbital one-body Hamiltonian \(h_{pq}\) and antisymmetrized
   two-body tensor \(\langle pq || rs \rangle\)
2. enumerate the determinant space with the bitstring/string helpers also used
   by the CASSCF code
3. build the dense electronic Hamiltonian matrix in that determinant basis by
   explicit second-quantized operator application
4. enumerate all unique single, double, and, when requested, triple
   excitations out of the reference determinant
5. assemble the cluster operator matrix \(T\), evaluate
   \(e^{-T} H e^{T} | \Phi_0 \rangle\) by the finite exponential series, and
   project the result onto the S/D/T manifolds
6. iterate the amplitudes with diagonal updates and DIIS until the projected
   residuals vanish

The overall data flow is:

```text
reference determinant
  -> spin-orbital h1 and g2
  -> determinant list
  -> dense Hamiltonian H
  -> excitation list (S/D or S/D/T)
  -> cluster operator T
  -> exp(-T) H exp(T) |Phi0>
  -> projected residuals
  -> diagonal update + DIIS
```

Because the excitation operator is nilpotent on a finite determinant space, the
matrix exponential terminates after finitely many terms. That makes this route
surprisingly compact and mathematically transparent for tiny systems.

The projection step is the key bridge back to ordinary coupled-cluster
language. The prototype still solves for amplitudes \(t_1\), \(t_2\), and
\(t_3\); it just obtains their residuals from a determinant-space object:

```text
exp(-T) H exp(T) |Phi0>
   -> project onto singles  => R1
   -> project onto doubles  => R2
   -> project onto triples  => R3   (for CCSDT variants only)
```

The drawback is scaling: the current prototype is intentionally capped at small
teaching cases (`kMaxSpinOrbitals = 16` and `kMaxDeterminants = 10000` in
`src/post_hf/cc/determinant_space.cpp`; `choose_rccsdt_backend` auto-routes
below `<= 12` spin orbitals and `<= 1200` determinants). It is meant
for correctness studies and classroom-scale examples such as `H2/STO-3G`,
`LiH/STO-3G`, and `B/STO-3G`, not for production coupled-cluster calculations
on larger molecules.

### A Good Teaching Test: LiH/STO-3G

`LiH/STO-3G` is the smallest practical RCCSDT regression case in the current
tree with a **measurable** triples contribution. It has 4 electrons and 6
spatial orbitals (12 spin orbitals), giving a non-empty triples excitation
manifold while still fitting the determinant-space prototype limit comfortably.

The expected triples correction is

\[
\Delta E_T = E_{\mathrm{CCSDT}} - E_{\mathrm{CCSD}} \approx -10^{-5}\;\mathrm{Hartree}.
\]

This is small enough that it would be invisible in a Hartree-Fock energy, but
large enough to verify definitively that the triples path is doing real work
and not merely reproducing the CCSD result. The Planck output prints both
correlation energies; students can subtract them directly to confirm the triples
correction has the expected sign and order of magnitude. Because this system
fits within the determinant-space backstop limit, the tensor and determinant
solvers can also be cross-checked against each other — both should agree to
near machine precision.

### A Good Open-Shell Teaching Test: B/STO-3G

Boron atom in STO-3G is the smallest non-trivial open-shell test case for the
unrestricted prototypes. It has 5 electrons with a half-filled \(2p\) shell,
producing a UHF reference with non-zero spin contamination. The cluster
amplitudes carry separate alpha and beta contributions, and both channels
couple into the triples residual.

`B/STO-3G` plays for `UCCSDT` the same role that `LiH/STO-3G` plays for
`RCCSDT`: it is small enough to fit inside the determinant-space limit but
still has a non-zero triples correction

\[
\Delta E_T = E_{\mathrm{UCCSDT}} - E_{\mathrm{UCCSD}} \neq 0.
\]

Students can inspect the Planck output to confirm that the unrestricted triples
path lowers the correlation energy relative to UCCSD, and that both alpha and
beta spin channels contribute to the triples amplitude tensor.

### The Tensor-Only Benchmark: BH3/STO-3G

`BH3/STO-3G` is qualitatively different from the two cases above. Boron
trihydride in STO-3G has 8 electrons and 8 spatial orbitals (16 spin orbitals:
B contributes 1s, 2s and three 2p functions, each H one 1s), so
\(o = 4\), \(v = 4\). That puts it beyond the determinant-space prototype
limit (12 spin orbitals, 1200 determinants) and beyond the backstop window
(\(C(16,8) = 12870 > 10000\)), even though it sits exactly at the backstop's
16-spin-orbital cap. It can only be solved by the pure restricted tensor
`RCCSDT` path, with no determinant cross-check available.

The input lives at `tests/inputs/regression/post_hf/bh3_rccsdt_sto3g.hfinp` but is
**not** a registered regression case; `ch4_rccsdt_sto3g` is the case that gates
the hand-written tensor path. BH3 remains the best *teaching* input because it
runs in about 0.1 s.

This makes it the smallest input that exercises the tensor machinery end-to-end
without a fallback. The molecule is planar with \(D_{3h}\) symmetry, which
constrains the molecular orbitals into irreducible representations of that
point group. In STO-3G the occupied space consists of three bonding orbitals
(one B–H bond per hydrogen arm) plus the boron 1s core, and the virtual space
is dominated by the empty boron \(2p_z\) perpendicular to the molecular plane.

BH3 is also significant from a correlation standpoint. The boron atom has
an incomplete valence shell, and in the planar geometry all three B–H bonds
involve the same central atom at roughly the same bond length. The T2
amplitudes are therefore not dominated by a single large pair but spread more
evenly across the occupied-virtual pairs, making this a moderately
multi-configurational system where triples corrections are non-negligible.

The triples correction is much larger than in `LiH/STO-3G`:

\[
\Delta E_T = E_{\mathrm{RCCSDT}} - E_{\mathrm{RCCSD}}
= -0.0533629 - (-0.0529972) \approx -3.7\times10^{-4}\;\mathrm{Hartree},
\]

about 35 times LiH's \(-1.0\times10^{-5}\), reflecting the richer
correlation structure relative to LiH's single correlated valence pair. The
hand-written tensor path and the generated route
(`rccsdt_backend optimized`) agree on \(E_{\mathrm{corr}}\) to
\(10^{-9}\).

From a pedagogical standpoint, `BH3/STO-3G` illustrates three things that the
smaller systems cannot:

1. **Pure tensor path**: the calculation must use the staged tensor pipeline —
   T1-dressing, restricted dressed intermediates, and the full spin-summation
   restoration — with no determinant solver as a safety net. Any error in the
   restricted CCSDT algebra shows up directly in the energy.

2. **Symmetry in the MO basis**: the \(D_{3h}\) symmetry of BH3 causes
   several MO pairs to be exactly degenerate, which means the triples residual
   has exact zeros for certain index combinations that would be non-zero in a
   lower-symmetry system. The code must handle these without division-by-zero
   in the denominator update.

3. **Scaling crossover**: with \(o = 4\) occupied and \(v = 4\) virtual spatial
   orbitals, the dense triples amplitude tensor has \(o^3 v^3 = 4096\)
   elements. This is small enough to store densely but large
   enough that the \(O(o^3 v^4)\) and \(O(o^4 v^3)\) contractions in R3 are
   non-trivial, making it a useful check that the contraction order and
   intermediate reuse in `tensor_backend.cpp` are correct.

### Perturbative Triples: CCSD(T)

Full CCSDT costs \(O(o^3v^5)\) per iteration and stores the \(o^3v^3\) triples
amplitudes. CCSD(T) estimates the triples' effect once, after CCSD has
converged, by perturbation theory. Its non-iterative \(O(o^3v^4)\) step is
what makes it the usual benchmark method.

**The formula.** With a canonical reference (\(f_{ov}=0\)) there are two
triples quantities, both projections onto the triply excited determinants:

\[
W_{ijk}^{abc} = \langle\Phi_{ijk}^{abc}|(V_N T_2)_C|0\rangle, \qquad
V_{ijk}^{abc} = \langle\Phi_{ijk}^{abc}|V_N T_1|0\rangle .
\]

\(W\) is connected. It comes from two contractions, one through a virtual
\(\langle bc\|dk\rangle t_{ij}^{ad}\) and one through an occupied
\(\langle lc\|jk\rangle t_{il}^{ab}\). Each is antisymmetrized by
\(P(i/jk)P(a/bc)\), giving 18 terms. \(V\) is **disconnected**: it is
\(P(i/jk)P(a/bc)\, t_i^a \langle jk\|bc\rangle\), 9 terms, a singles
amplitude next to an untouched double-excitation integral. In spin orbitals,

\[
E_{(T)} = \frac{1}{36}\sum_{ijkabc} \frac{(W_{ijk}^{abc} + V_{ijk}^{abc})\,W_{ijk}^{abc}}{D_{ijk}^{abc}},
\qquad D_{ijk}^{abc} = \varepsilon_i+\varepsilon_j+\varepsilon_k-\varepsilon_a-\varepsilon_b-\varepsilon_c .
\]

The \(W^2/D\) part is the fourth-order triples energy. The \(VW/D\) part is
the fifth-order singles–triples coupling that defines "(T)".

**How ccgen derives it.** A CC residual is \(\langle\Phi|\bar H|0\rangle\), with
\(\bar H\) from the BCH expansion. (T) needs no \(\bar H\), only two bare
operator products, \(V_N T_2\) and \(V_N T_1\), projected onto triples. So
`python/ccgen/methods/ccsd_t.py` multiplies the operators, projects each
product with the same Wick machinery the residuals use, and keeps \(W\)'s
connected terms. Two things in the generator assumed every product is
connected, which is true for BCH commutators:

- The projector always asked Wick for connected contractions, so
  `connected_only=False` did nothing and \(V\) came out empty. The flag now
  reaches the projector. The default is unchanged, and the CCSD and CCSDT
  equations are byte-identical.
- The manifold pre-filter drops disconnected products before projection. The
  (T) builder skips it; two small products need no pre-pruning.

The first test was numeric. Evaluated at PySCF's converged GCCSD amplitudes,
the generated \(W\) and \(V\) reproduce PySCF's spin-orbital (T) to
\(\le 4.8\times10^{-12}\) on water, C1 H\(_2\)O\(_2\) and the OH doublet.
Dropping \(V\) misses by \(9.9\times10^{-5}\). Flipping one \(W\) term
misses by \(1.3\times10^{-3}\).

**The restricted form needs one spin block.** A closed shell has four kinds
of triples block: aaa, bbb, aab and abb. By spin symmetry aaa = bbb and
aab = abb. The lone β index can sit in any of three occupied and three
virtual places, giving nine aab arrangements and nine abb. The spin-orbital
sum is therefore

\[
E_{(T)} = \frac{2\,S_{aaa} + 18\,S_{aab}}{36} = \frac{S_{aaa}}{18} + \frac{S_{aab}}{2},
\qquad S_{\rm blk} = \sum_{\rm blk}\frac{(W+V)W}{D} .
\]

`spin_adapt_equations` lowers \(W\) and \(V\) onto the aab block: 24 and 6
terms, in spatial \(t_1\), \(t_2\) and the plain \(\langle pq|rs\rangle\). The
all-α block is not a second integration. It is half the full antisymmetrizer
over the three virtuals applied to the aab block, for \(W\) and \(V\) alike:

\[
X_{aaa}(abc,ijk) = \tfrac12 \sum_{P\in S_3} \operatorname{sign}(P)\,
X_{aab}(P(abc),ijk).
\]

This was found numerically. A least-squares fit of the aaa block onto the six
virtual permutations of the aab block gave coefficients \(\pm\tfrac12\), with
a relative residual of \(4\times10^{-14}\). Through this identity the
restricted (T) matches PySCF's RHF `ccsd_t` to
\(\le 5.6\times10^{-12}\). A factor of 1 instead of ½ misses by
\(2.3\times10^{-4}\).

**One detail that cost 2e-11.** PySCF builds \(D\) from the diagonal of the
Fock matrix, not from the SCF's orbital energies. At a finite SCF tolerance
the two differ by the SCF residual. Using `mf.mo_energy` on C1 H\(_2\)O\(_2\)
6-31G put the restricted (T) \(1.9\times10^{-11}\) off, and only that case.
Compare like with like: the denominator must come from the same orbital
energies the CCSD amplitudes were solved with.

**Running it.** `correlation ccsd(t)` runs the generated spatial RCCSD
(`ccsd_gen`). At convergence `run_rccgen` passes its t1/t2 to
`compute_rccsd_t_energy` (`src/post_hf/cc/ccsd_t.cpp`), which evaluates the
generated \(W\) and \(V\) kernels from `ccsd_t_planck_generated.cpp`. Until
2026-11-22 it ran the hand-written spin-orbital RCCSD and projected its
amplitudes to the spatial layout. Both routes give the same E(T) to every
printed digit, but the spin-orbital solver was 48–59× slower.

It matches PySCF's CCSD(T) to every printed digit on water (STO-3G and 6-31G)
and C1 H\(_2\)O\(_2\) 6-31G (`*_rccsd_t_*`). One trap appeared while setting
up those references. PySCF's built-in STO-3G and 6-31G are not quite Planck's
GBS files: on water the Hartree-Fock energies differed by \(2.4\times10^{-8}\).
That looks like a Planck defect, but loading Planck's own files into PySCF
(`parse_gaussian.load`) closes it to every digit. When two codes disagree at
\(10^{-8}\), check that they are solving the same basis before looking for a
bug.

**Batching.** ccgen emits each kernel in two shapes from the same terms:
the full \(o^3v^3\) tensor, and one \((a,b,c)\) block of \(o^3\) values. The
production path loops over virtual triples \(a \ge b \ge c\). For each it
builds \(W\) and \(V\) for the six orderings, adds every distinct ordering
to \(S_{aab}\), and adds \(6\times\) the antisymmetrized block to
\(S_{aaa}\) when all three differ. No \(o^3v^3\) tensor is formed.

The triples are threaded with OpenMP. Each triple's energy goes into its
own slot, and the slots are summed in a fixed order afterwards. That makes
\(E_{(T)}\) bitwise identical at any thread count. A reduction summed in
thread-completion order would not be; that is the DFT-grid jitter lesson.
At `verbosity verbose` the full-tensor kernels still run on small systems
and the difference is logged (\(\le 1.4\times10^{-16}\)). The regression
suite gates it, so the reference version cannot silently go stale.

A small fixture can hide a whole code path. Water in STO-3G has only two
virtual orbitals, so no triple has \(a > b > c\) and \(S_{aaa}\) is zero
there. A deliberately wrong \(S_{aaa}\) factor passes that case and fails
water 6-31G by \(7.6\times10^{-6}\). Before trusting a gate, check that its
fixture reaches the code being tested.

**Open shells: UCCSD(T).** `correlation uccsd(t)` runs the generated
`uccsd_gen` and adds the unrestricted (T). The same two operator products are
lowered onto all four triples blocks. There is no closed-shell shortcut,
because α and β orbitals differ:

\[
E_{(T)} = \frac{S_{aaa} + S_{bbb}}{36} + \frac{S_{aab} + S_{abb}}{4}.
\]

A pure block occurs once in the spin-orbital sum and a mixed block nine
times. With α = β this reduces to the restricted formula above. Each block
uses its own α or β orbital energies in \(D\), taken from the diagonal of
that spin's Fock block.

OH and water\(^+\) in 6-31G match PySCF's UCCSD(T) to the last printed
digit, with the same \(\langle S^2\rangle\) in both codes. One more
reference trap showed up here: with PySCF's UHF converged only on the
energy (1e-12), water\(^+\) missed by \(2\times10^{-11}\). Converging the
orbital gradient as well (1e-10) closed it to \(10^{-15}\). For open-shell
references, converge the orbitals, not just the energy.

UCCSD(T) needs the generated UCC kernels (`-DPLANCK_CC_UCC=ON`). The
hand-written UCCSD is a determinant-space solver and has no amplitude
blocks to hand over.

### Open-Shell CC on an ROHF Reference

UHF gives each spin its own orbitals and pays for it with spin
contamination. ROHF keeps one set of spatial orbitals and a spin-pure
determinant, which makes it the usual reference for open-shell CC. It also
breaks an assumption every canonical CC code makes quietly.

**ROHF orbitals diagonalize neither spin Fock.** Each spin still has its
own Fock operator, \(F^\alpha\) and \(F^\beta\), built from its own density.
The ROHF equations make only the *effective* (Roothaan) Fock stationary, so
the occupied–virtual blocks of the spin Focks, in the common orbitals,

\[
f^\sigma_{ia} = \langle i | F^\sigma | a \rangle ,
\]

are in general not zero. On OH / 6-31G\* they are what ROMP2's singles
correction \(\sum |f_{ia}|^2/(\varepsilon_i-\varepsilon_a)\) measures,
−2.7 mE\(_h\). A canonical HF reference has \(f_{ia}=0\), the Brillouin
condition. Most CC derivations, and many codes, use it to drop every term
with an \(f_{ia}\) factor.

**The CC equations do not need the Brillouin condition.** Coupled cluster
is defined by projections of the similarity-transformed Hamiltonian,

\[
E = \langle 0 | e^{-T} H e^{T} | 0 \rangle, \qquad
0 = \langle \Phi_\mu | e^{-T} H e^{T} | 0 \rangle ,
\]

for *any* reference determinant \(|0\rangle\). The \(f_{ia}\) terms are
part of \(H\), and dropping them is only exact when they vanish. Kept,
they are a small part of the algebra:

| | CCSD | CCSDT | CCSDTQ |
|---|---|---|---|
| terms with an \(f_{ov}\) factor | 8 of 85 | 24 of 510 | 81 of 3,253 |
| their share of the contraction cost (o = 10, v = 50) | 0.36 % | 0.44 % | 0.52 % |

Each is a Fock-times-amplitude contraction, lower order than the leading
ERI terms. The energy picks up \(\sum_{ia} f_{ia} t_i^a\), and the singles
residual gains a driving term \(f_{ia}\): \(T_1\) is no longer
second-order small.

The determinant-space solver (above) shows this directly. It builds the
full Hamiltonian matrix from \(h_{pq}\) and \(\langle pq||rs\rangle\) and
solves the projected equations exactly, so it never sees a Fock block.
Handed the ROHF orbitals, it gives PySCF's `cc.UCCSD(rohf)` to every
printed digit (`uccsd`, OH and NH\(_2\) / STO-3G) with no code change but
the reference. The generated UCC kernels get the same result once the
generator keeps the \(f_{ov}\) terms (`uccsd_gen` … `uccsdtqph_gen`). The
runtime always passed the full \(f_{oo}\), \(f_{ov}\), \(f_{vv}\) blocks;
only the dressed emit dropped the \(f_{ov}\) terms, because RCC references
are canonical.

**Orbital energies are only a preconditioner.** Both solvers update the
amplitudes by \(t \leftarrow t + R/D\), with \(D\) built from orbital
energies. \(R\) contains every Fock element, so the converged amplitudes do
not depend on \(D\); it only sets the step. For ROHF, Planck uses
\(\varepsilon^\sigma_p = (C^\mathsf{T} F^\sigma C)_{pp}\), the diagonal of
each spin's Fock.

**CCSD does not care which orbitals span each space.** The CCSD energy is
invariant to rotations among the occupied orbitals of one spin, and among
its virtuals. A rotation re-mixes amplitudes, but \(e^{T}|0\rangle\) spans
the same states. This is why the unrotated ROHF orbitals serve, even though
their \(f_{oo}\) and \(f_{vv}\) blocks are not diagonal: the off-diagonal
elements are simply more Fock terms in \(R\).

**Semicanonical orbitals** (Knowles, Andrews, Amos, Handy and Pople, Chem.
Phys. Lett. 186, 130 (1991)) make the choice that perturbation theory
needs. For each spin, diagonalize \(F^\sigma\) within that spin's occupied
block and, separately, its virtual block:

| spin | occupied block | virtual block |
|---|---|---|
| α | closed + open | virtual |
| β | closed | open + virtual |

Afterwards \(f^\sigma_{oo}\) and \(f^\sigma_{vv}\) are diagonal and
\(f^\sigma_{ov}\) is still not zero; no rotation that keeps the occupied
spaces fixed can remove it. The orbitals are now different for α and β,
like UHF's, but the determinant, the densities and the ROHF energy are
unchanged. `SCF::semicanonicalize_rohf` (`src/scf/semicanonical.cpp`) does
this for ROMP2 and for generated UCC. In `run_uccgen` every user of the CC
orbitals reads them from the one semicanonical reference: the integral
transform, the Fock blocks, the restart, the density's AO transform and the
amplitude checkpoint. A consumer reading the SCF's unrotated coefficients
would silently mix two bases.

**(T) is not invariant, so it fixes the orbitals.** The perturbative
triples divide by the diagonal \(D_{ijk}^{abc} = \varepsilon_i +
\varepsilon_j + \varepsilon_k - \varepsilon_a - \varepsilon_b -
\varepsilon_c\). That is the right zeroth-order operator only when
\(f_{oo}\) and \(f_{vv}\) are diagonal. On any other orbitals, (T) is a
different, orbital-dependent number. ROHF-CCSD(T) is defined on
semicanonical orbitals (Watts, Gauss and Bartlett, J. Chem. Phys. 98, 8718
(1993)).

\(f_{ov}\) also adds to the disconnected part of the triples. Projecting
\(F_N T_2\) onto the triply excited determinants gives

\[
V_{ijk}^{abc} = P(i/jk)\,P(a/bc)\,\bigl[\, t_i^a \langle jk||bc\rangle
 + f_{ia}\, t_{jk}^{bc} \,\bigr],
\]

nine new terms beside the nine \(t_1\) terms. They come from the same
generator call (`build_ccsd_t_equations(general_fock=True)`, used by the
unrestricted (T)); the restricted (T) keeps \(f_{ov}=0\). The energy
formula is unchanged:
\(E_{(T)} = \tfrac{1}{36}\sum (W+V)\,W/D\).

**Validation, and one trick worth knowing.** PySCF's `uccsd_t` already
contracts \(f_{vo}\,t_2\) and takes \(D\) from the Fock diagonal, so it is
ROHF-CCSD(T) when handed the semicanonical orbitals
(`cc.UCCSD(mf, mo_coeff=semicanonical)`), and an orbital-dependent number
otherwise. Psi4's `ccenergy` semicanonicalizes by itself and serves as an
independent check:

| OH / 6-31G\* (Cartesian) | \(E_\text{corr}\)(CCSD) | \(E_{(T)}\) |
|---|---|---|
| Planck | −0.1593776844 | −0.0013522907 |
| PySCF, semicanonical orbitals | −0.1593776844 | −0.0013522907 |
| Psi4 `ccenergy` | −0.1593776861 | −0.0013522908 |

Psi4 differs in its last digits because it uses its own basis library and
Bohr constant, not because of the method.

Higher ranks have no outside ROHF reference, but they do not need one. CC
truncated at the number of electrons is FCI, and FCI does not depend on the
reference. So ROHF `uccsdt_gen` on the Li atom (3 electrons) and ROHF `uccsdtq` on
triplet Be (4 electrons) must equal FCI, and both do, to every printed
digit. The same trick tests any CC code at any rank on a reference no other
program accepts.

Cases: `tests/inputs/regression/rohf_correlation/*_rohf_ucc*`, references
in `tests/pyscf/rohf_uccsd_references.py` and
`tests/pyscf/rohf_ucc_generated_references.py`, design in
`docs/ROHF_CC_GENERATED_SCOPE.md`.

### The Λ Equations

The CC energy is not variational: it is a projection, \(E = \langle 0|\bar H|0\rangle\)
with \(\bar H = e^{-T} H e^{T}\), and it is not stationary in \(T\). So
the energy alone gives no density and no cheap derivative. The fix is a
Lagrangian that *is* stationary:

\[
\mathcal{L}(T, \Lambda) = E(T) + \sum_\mu \lambda_\mu R_\mu(T),
\]

where \(R_\mu = \langle\mu|\bar H|0\rangle\) are the T residuals. Making
\(\mathcal{L}\) stationary in \(\lambda\) gives back \(R_\mu = 0\), the T
equations. Making it stationary in \(t_\nu\) gives the **Λ equations**,

\[
\frac{\partial E}{\partial t_\nu} + \sum_\mu \lambda_\mu \frac{\partial R_\mu}{\partial t_\nu} = 0,
\]

one linear set per excitation rank. With both converged, \(\mathcal{L} = E\)
and every first-order property is \(\partial\mathcal{L}\) with respect to
the operator's integrals: the densities.

**How Planck gets them.** Hand-written Λ-CCSD exists in most codes;
Λ-CCSDT and beyond almost nowhere. Planck does not derive Λ separately. ccgen
already has the T equations as symbolic terms, so it builds \(\mathcal{L}\)
from them and differentiates: each Λ term is an \(\mathcal{L}\) term with one
\(t\) factor removed and its indices freed (`python/ccgen/lagrangian.py`).
That works at any rank, restricted or unrestricted, and the result goes
through the same factorizer and GEMM lowering as the T kernels.

Two details decide whether the kernels are right:

- **Symmetry.** \(\partial\mathcal{L}/\partial t\) treats every stored
  amplitude element as independent, but the elements are not: a spatial
  \(t_2\) has \(t_{ij}^{ab} = t_{ji}^{ba}\), and a UCC same-spin block is
  antisymmetric. The residual for an independent element is the derivative
  summed over the block's symmetry group,
  \(R = \sum_g s_g\, g(G)\). The group comes from the block's spins: signed
  permutations within each (space, spin) class, plus the closed-shell spin
  flip for a balanced restricted block. At rank 2 that is the pair symmetry,
  at rank 3 the aab group the T kernels already use.
- **The Jacobi diagonal.** The solver is the T solver's Jacobi + DIIS with
  T frozen. Its step divides by the diagonal of the Λ equations,
  \(c_n D\), where \(D = \sum \varepsilon_{\text{occ}} - \sum \varepsilon_{\text{vir}}\)
  as for T and \(c_n\) is the λ weight times the group order: 1, 1/2, 1/9
  for restricted ranks 1–3, and 1 for every UCC block. ccgen computes it
  when it emits the kernels.

The converged λ does not depend on \(c_n\); it only sets how fast the
iteration gets there. So a wrong \(c_n\) shows up as slow or failed
convergence, never as a wrong λ. The gates therefore test the kernels
directly: the emitted C++ text, evaluated with numpy, against the Python
Λ residual, for every block (restricted and UCC, ranks 2–3); and the
converged λ of water/6-31G against the spatial Λ equations solved at
PySCF's RCCSD amplitudes (`water_rccsd_lambda_631g`). For water Λ converges
in 16 iterations, as many as T.

The restricted λ is the multiplier of Planck's spatial parametrization,
not PySCF's RCCSD λ, so it cannot be compared with PySCF directly; what
can be compared is what does not depend on that choice (the energy
derivative, and later the densities). The unrestricted λ is PySCF's
UCCSD λ unscaled, because the UCC weights make the Lagrangian the
spin-orbital one restricted to stored blocks.

Run the \(\Lambda\) solver with `cc_lambda .true.` after any generated method.
Requesting `cc_density .true.` automatically solves \(\Lambda\) and builds the
unrelaxed/relaxed CC one-particle density, dipole moment, and natural orbitals
(and occupations) for both RCC (`src/post_hf/cc/rccgen.cpp`) and UCC
(`src/post_hf/cc/uccgen.cpp`).

---

## 17. Full Configuration Interaction (FCI)

### What FCI Is

Hartree-Fock approximates the many-electron wavefunction by a *single* Slater
determinant — the antisymmetrized product of the occupied molecular orbitals.
This is a mean-field picture: each electron feels the *average* field of the
others, but their instantaneous, position-dependent avoidance of one another —
**electron correlation** — is missing.

Full Configuration Interaction restores correlation *exactly within the chosen
basis set*. The idea is simple: instead of one determinant, expand the
wavefunction in **all** determinants that can be built from the available
spin-orbitals, and let the variational principle fix the coefficients:

\[
|\Psi_{\text{FCI}}\rangle = \sum_I c_I\, |D_I\rangle .
\]

Here \(I\) runs over every way of placing the \(N\) electrons into the \(2K\)
spin-orbitals generated by \(K\) spatial molecular orbitals. Substituting this
expansion into the time-independent Schrödinger equation
\(\hat H |\Psi\rangle = E|\Psi\rangle\) and projecting onto each determinant
turns the problem into a matrix eigenvalue equation

\[
\mathbf{H}\,\mathbf{c} = E\,\mathbf{c}, \qquad
H_{IJ} = \langle D_I | \hat H | D_J \rangle ,
\]

whose lowest eigenvalue is the **exact** ground-state energy for that basis. As
the one-electron basis approaches completeness, the FCI energy approaches the
true non-relativistic Born-Oppenheimer energy. FCI is therefore the gold
standard: every approximate correlation method (MP2, CCSD, CASSCF, …) is, in the
end, an attempt to capture as much of the FCI answer as possible at lower cost.

### The Electronic Hamiltonian in Second Quantization

In the molecular-orbital basis the non-relativistic electronic Hamiltonian is

\[
\hat H = \sum_{pq} h_{pq}\, \hat a_p^\dagger \hat a_q
       + \tfrac{1}{2} \sum_{pqrs} (pq|rs)\, \hat a_p^\dagger \hat a_r^\dagger \hat a_s \hat a_q
       + E_{\text{nuc}},
\]

where the one-electron integrals carry the kinetic energy and
electron-nuclear attraction,

\[
h_{pq} = \int \phi_p^*(\mathbf r)\left[ -\tfrac{1}{2}\nabla^2
        - \sum_A \frac{Z_A}{|\mathbf r - \mathbf R_A|} \right]\phi_q(\mathbf r)\,d\mathbf r ,
\]

the two-electron integrals are the Coulomb repulsions in chemists' notation,

\[
(pq|rs) = \iint \frac{\phi_p^*(\mathbf r_1)\phi_q(\mathbf r_1)\,
                       \phi_r^*(\mathbf r_2)\phi_s(\mathbf r_2)}
                      {|\mathbf r_1 - \mathbf r_2|}\, d\mathbf r_1\, d\mathbf r_2 ,
\]

and \(E_{\text{nuc}}\) is the (constant) nuclear repulsion. The operators
\(\hat a_p^\dagger\) and \(\hat a_q\) create and annihilate an electron in
spin-orbital \(p\), \(q\); their anticommutation algebra is what builds the
antisymmetry of the wavefunction directly into the bookkeeping. Diagonalizing
\(\hat H\) in the determinant basis is exactly the matrix problem above, with
\(E_{\text{nuc}}\) shifting every diagonal element by the same constant.

### The Determinant Expansion and Its Size

For a closed-shell, spin-restricted reference, the determinants are conveniently
labeled by an **alpha string** and a **beta string** — bitmasks recording which
spatial orbitals carry an up-spin and a down-spin electron, respectively. With
\(K\) spatial orbitals,
\(N_\alpha\) alpha and \(N_\beta\) beta electrons, the number of determinants is

\[
N_{\text{det}} = \binom{K}{N_\alpha}\binom{K}{N_\beta} .
\]

This is the defining feature — and curse — of FCI: the dimension grows
**factorially**. Water in STO-3G (\(K=7\), \(N_\alpha=N_\beta=5\)) gives
\(\binom{7}{5}^2 = 21^2 = 441\) determinants, trivially diagonalizable. The same
molecule in cc-pVDZ (\(K=24\)) gives \(\binom{24}{5}^2 \approx 1.8\times 10^9\) —
already intractable by dense diagonalization. FCI is thus an exact method that is
only *affordable* for small molecules in small bases, which is precisely why it
serves as a benchmark rather than a production method, and why any practical
computations must cap the allowed determinant count.

Because the alpha and beta strings are independent, the CI coefficient vector has
the natural structure of a matrix \(c_{I_\alpha I_\beta}\). This factorization is
what makes the determinant-driven (string-based) algorithms efficient: a single
excitation acts on only one spin string at a time.

### Matrix Elements: the Slater-Condon Rules

The Hamiltonian is a sum of one- and two-electron operators, so a matrix element
\(\langle D_I | \hat H | D_J \rangle\) vanishes unless the determinants differ by
**at most two** spin-orbitals. This dramatic sparsity is captured by the
**Slater-Condon rules**, organized by the number of differing orbitals:

- **Identical determinants** (\(D_I = D_J\)) — the diagonal:
  \[
  H_{II} = \sum_{i\in D_I} h_{ii}
         + \tfrac{1}{2}\sum_{i,j\in D_I}\big[(ii|jj) - (ij|ji)\big],
  \]
  i.e. the sum of one-electron energies plus all Coulomb minus exchange pair
  interactions among the occupied orbitals.

- **Single excitation** (\(D_I\) and \(D_J\) differ in one orbital,
  \(p \to q\)):
  \[
  H_{IJ} = \gamma\left[ h_{pq}
         + \sum_{i\in D_I\cap D_J}\big[(pq|ii) - (pi|iq)\big]\right],
  \]
  where \(\gamma=\pm 1\) is a parity (sign) factor from reordering the
  second-quantized operators past the intervening occupied orbitals.

- **Double excitation** (two orbitals differ, \(pr \to qs\)):
  \[
  H_{IJ} = \gamma\big[(pq|rs) - (ps|rq)\big],
  \]
  a pure two-electron term.

- **Three or more differences**: \(H_{IJ} = 0\).

The parity factors are the only subtle part. They arise because
\(\hat a_p^\dagger \hat a_q\) acting on a determinant must move the operator past
every occupied orbital between positions \(p\) and \(q\); each transposition
flips the sign. When determinants are stored as bitmasks, this sign is obtained
directly by counting the set bits lying between \(p\) and \(q\), rather than
re-deriving the permutation each time.

### Solving the Eigenvalue Problem: Davidson

We only want the lowest one (or few) eigenpairs of a very large, very sparse,
real-symmetric matrix. Forming \(\mathbf H\) densely costs
\(O(N_{\text{det}}^2)\) storage and is wasteful when only a handful of roots are
needed. The **Davidson algorithm** is the standard answer:

1. Start from a guess vector (typically the unit vector on the lowest-diagonal
   determinant) and build a small subspace \(\mathbf V\).
2. Project the Hamiltonian into the subspace, \(\tilde{\mathbf H} = \mathbf V^\top \mathbf H \mathbf V\),
   and diagonalize the small matrix to get a Ritz pair \((\theta, \mathbf x)\).
3. Form the **residual** \(\mathbf r = (\mathbf H - \theta\mathbf 1)\mathbf V\mathbf x\).
   If \(\|\mathbf r\|\) is below tolerance, the root is converged.
4. Otherwise **precondition** the residual with the diagonal,
   \(\delta_i = r_i / (\theta - H_{ii})\), orthogonalize it against the current
   subspace, append it to \(\mathbf V\), and repeat.

The only operation Davidson needs is the **matrix-vector product**
\(\boldsymbol\sigma = \mathbf H\,\mathbf c\) (the "sigma build"), which can be
evaluated determinant-by-determinant via the Slater-Condon rules without ever
storing \(\mathbf H\). For determinant spaces small enough to diagonalize
directly, one simply forms the dense matrix and uses a standard eigensolver; for
larger spaces the Davidson sigma-build is the only viable route.

### Correlation Energy and the Reference

The FCI **correlation energy** is the difference between the exact (in-basis)
energy and the Hartree-Fock reference:

\[
E_{\text{corr}}^{\text{FCI}} = E_{\text{FCI}} - E_{\text{RHF}} .
\]

By the variational principle \(E_{\text{FCI}} \le E_{\text{RHF}}\), so the
correlation energy is always negative — adding determinants can only lower the
energy. The Hartree-Fock determinant is itself one of the \(D_I\), and it
normally dominates the expansion (its coefficient is close to 1) when the
single-reference picture is qualitatively correct. When that coefficient drops
substantially — for stretched bonds, diradicals, or transition-metal centers —
the system is **multireference**, and methods built around a single determinant
(like MP2 or CCSD) degrade while FCI (and its active-space cousin CASSCF) remain
correct.

A property worth emphasizing is that the FCI **total** energy is *invariant to
the choice of reference orbitals*. Any non-singular linear transformation of the
one-particle basis (for example, switching from restricted to open-shell orbitals
for a radical) merely re-expresses the *same* complete determinant space; the
diagonalization of \(\mathbf H\) over that space returns the same lowest
eigenvalue. The orbitals are scaffolding, not part of the answer. The
*correlation* energy is the one reference-dependent quantity, because it is
defined relative to a particular reference, \(E_{\text{corr}} = E_{\text{FCI}}
- E_{\text{ref}}\); different references (e.g. restricted vs. open-shell) give the
same \(E_{\text{FCI}}\) but partition it differently into "reference" and
"correlation."

A subtle but important property: FCI is **size-extensive** and
**size-consistent** — the energy of two infinitely separated fragments equals the
sum of the fragment energies. *Truncated* CI (CISD, CISDT, …) loses this
property, which is the deep reason coupled cluster, not truncated CI, became the
workhorse for size-extensive correlation. FCI sits above all of them as the
untruncated limit.

### Relationship to Other Correlation Methods

FCI is the conceptual hub of the correlated methods:

- **MP2** (§13) is the leading term of a perturbation series whose infinite
  resummation would give FCI; it captures dynamic correlation cheaply but
  perturbatively.
- **Coupled cluster** (§16) reaches FCI in the limit of including all excitation
  ranks (CCSD → CCSDT → … → CCSDTQ… → FCI), trading the linear CI expansion for
  an exponential ansatz \(e^{\hat T}\) that restores size-extensivity at each
  truncation.
- **CASSCF** (§19) is *FCI restricted to an active space* of chemically important
  orbitals, with the orbitals themselves variationally optimized. FCI is the
  special case in which the active space is the entire orbital basis and no
  orbital optimization is performed.

All three share the same conceptual core — a determinant expansion diagonalized
under the Slater-Condon rules — and differ only in how that expansion is
truncated, resummed, or restricted.

---

## 18. Full CI Quantum Monte Carlo (FCIQMC)

### Why a Stochastic FCI

§17 ended on FCI's virtue — it is exact within the basis — and its vice: the
determinant count grows factorially. Planck's own measurements put the practical
ceiling around \(n_{\text{act}} \approx 12\); at 14 active orbitals a full CI is
roughly three days of compute, at 16 about 208 days, at 18 some 36 years. The
wall is *time* long before it is memory: an \(n_{\text{act}} = 14\) CI vector is
only 0.09 GB.

FCIQMC attacks the same eigenvalue problem without ever storing the vector. The
observation is that we rarely need every coefficient — we need the **energy**,
and the energy is an average. So instead of solving for \(\mathbf{c}\), we
maintain a *population of signed walkers* whose distribution over determinants is
proportional to \(\mathbf{c}\), and read the energy off that population.

The trade is exactness for a *statistical* answer: FCIQMC returns an energy with
an error bar, and the error bar shrinks as \(1/\sqrt{N_{\text{samples}}}\).

### Imaginary-Time Propagation

The method rests on one idea. Take the Schrödinger equation and replace
\(t \to -i\tau\):

\[
-\frac{\partial |\Psi(\tau)\rangle}{\partial \tau} = (\hat H - S) |\Psi(\tau)\rangle
\qquad\Longrightarrow\qquad
|\Psi(\tau)\rangle = e^{-\tau(\hat H - S)} |\Psi(0)\rangle .
\]

Expand the starting state in exact eigenstates,
\(|\Psi(0)\rangle = \sum_i a_i |\phi_i\rangle\). Each component decays at its own
rate:

\[
|\Psi(\tau)\rangle = \sum_i a_i e^{-\tau(E_i - S)} |\phi_i\rangle .
\]

Because \(E_0 < E_1 \le E_2 \le \dots\), every excited component decays *faster*
than the ground state. Wait long enough and only \(|\phi_0\rangle\) survives —
imaginary-time propagation is a filter that projects onto the ground state. The
shift \(S\) is a free parameter fixing the overall normalization; when
\(S = E_0\) the surviving component neither grows nor decays.

In practice we take small finite steps, first order in \(\mathrm{d}\tau\):

\[
c_I(\tau + \mathrm{d}\tau) = c_I(\tau)
  - \mathrm{d}\tau \sum_J (H_{IJ} - S\,\delta_{IJ})\, c_J(\tau) .
\]

Splitting the diagonal from the off-diagonal gives the algorithm's three moves:

\[
c_I \leftarrow \underbrace{c_I\,[\,1 - \mathrm{d}\tau (H_{II} - S)\,]}_{\text{death / cloning}}
     \;\underbrace{-\;\mathrm{d}\tau \sum_{J \ne I} H_{IJ} c_J}_{\text{spawning}} .
\]

**Death** scales a determinant's own weight by its diagonal element. **Spawning**
sends weight from occupied determinants to their connections. And when two spawns
of *opposite sign* land on the same determinant they cancel — **annihilation** —
which is what controls the sign problem.

### Walkers, and Why Annihilation Is Free

Conceptually, a walker population is a map from determinant to signed real
weight (which Planck provides as `WalkerPopulation` in
`src/post_hf/ci/fciqmc.h` for small teaching tests, where `_walkers[det] += w`
annihilates on the fly). In the production driver `run_fciqmc`
(`src/post_hf/fciqmc_driver.cpp`), Planck stores the live population in
`CanonicalWalkerPopulation` (`src/post_hf/ci/fciqmc.h`), a sorted
`std::vector<std::pair<DetKey, Weight>>` without hash-table overhead: spawns
are accumulated per hash bin in `SpawnAccumulator`, sorted/folded to cancel
opposite signs, and merged canonically across bins into the next
`CanonicalWalkerPopulation` inside `propagate_stochastic`
(`src/post_hf/ci/fciqmc.cpp`). This keeps annihilation exact while preserving
bitwise thread-count invariance.

Two further points are easy to miss:

- **Weights are real, not integer counts.** The original method used integer
  walkers; real weights remove spawning discretization noise without changing the
  structure. Planck still applies *stochastic rounding* to a `granularity`,
  because without any discretization the propagator is scale-invariant and the
  statistical error stops depending on population at all.
- **The map holds only occupied determinants.** This is the whole point: the
  memory footprint tracks the *occupied* space, not the enumerated one. For the
  target regime the enumerated space would not fit in memory at all.

### Sampling the Off-Diagonal: `p_gen`

Spawning as written sums over *every* connection \(J\) of \(I\). For a real
Hamiltonian that is hundreds of determinants per parent (N₂/STO-3G: 609), and
enumerating them defeats the purpose. So we **sample**: draw one connection at
random and reweight by the probability of having drawn it.

\[
\sum_{J \ne I} H_{IJ} c_J
\;\approx\;
\frac{H_{IJ}\, c_I}{p_{\text{gen}}(J \mid I)}
\qquad\text{for a single draw } J .
\]

The estimator is unbiased **only if `p_gen` is the true probability the generator
produced that excitation**. This is the most dangerous quantity in the method,
and it is worth being explicit about why: every other step fails loudly, whereas
a `p_gen` that disagrees with the sampler's actual distribution produces a
plausible, converged, **wrong** energy.

Planck's generator picks an excitation class uniformly among the non-empty ones,
then picks uniformly within that class, giving

\[
p_{\text{gen}} = \frac{1}{n_{\text{live}}} \cdot \frac{1}{|{\text{class}}|} .
\]

Note this is deliberately **non-uniform** across connections — it varies by more
than 10× on N₂/STO-3G. Non-uniformity is not a bug; a *mis-reported* `p_gen` is.
The gate therefore tests agreement between the reported `p_gen` and the observed
draw frequencies, never uniformity.

Two lessons from building it are worth carrying:

- **Support and frequency are separate failure modes.** A generator that can
  *never* reach some excitation passes a frequency-only check.
- **When a sampled quantity is used as a divisor, unbiasedness is the wrong
  property to verify.** Estimating an acceptance rate from the same call that
  uses it gives an unbiased estimate of \(p_{\text{gen}}\) — but the spawn needs
  \(1/p_{\text{gen}}\), and \(\mathbb{E}[1/X] \neq 1/\mathbb{E}[X]\). Measured at
  \(p_{\text{accept}} = 0.3\), the mean of \(1/p_{\text{gen}}\) came out 1.72×
  too large while the mean of \(p_{\text{gen}}\) was correct to 0.1 %.

### Population Control and the Shift

Left alone the population grows or collapses exponentially. The shift \(S\) is
fed back to hold it steady (`ShiftController`):

\[
S \leftarrow S - \frac{\zeta}{A\,\mathrm{d}\tau} \ln\frac{N}{N_{\text{prev}}}
              - \frac{\xi}{A\,\mathrm{d}\tau} \ln\frac{N}{N_{\text{target}}} .
\]

The first term responds to the growth *rate*; the second supplies a restoring
force toward the target. Both are needed — the textbook single-term form responds
only to the rate and therefore **never targets a population**: measured, the final
population came out proportional to the starting one across a 1000× range.

The \(A\,\mathrm{d}\tau\) denominator is what makes \(\zeta\) dimensionless and
transferable across timesteps. Dropping it is equivalent to rescaling \(\zeta\)
and \(\xi\), which no tradeoff test detects — a parameter's *units* cannot be
gated by a test that only asserts the shape of a tradeoff in that parameter.

### Two Estimators, and Why Both

Once the population is stationary, the shift fluctuates around the ground-state
energy, so its running average is the **shift energy**.

The **projected energy** is independent arithmetic on the same population:

\[
E_{\text{proj}} = H_{00} + \frac{\sum_{J \ne 0} H_{0J}\, c_J}{c_0},
\]

projecting the sampled wavefunction onto a chosen reference \(|D_0\rangle\).

They share no arithmetic, which makes their agreement a strong check — and their
*disagreement* diagnostic. **Neither dominates, and Planck computes both because
each is blind to a failure the other catches:**

- On N₂ at too large a timestep, the reference determinant oscillated in sign
  (mean \(|c_0| = 91.75\) but mean signed \(c_0 = -7.50\)). The **shift read
  0.14σ from exact** while the dynamics were unstable — a single-estimator
  implementation would have reported a perfect-looking answer. The projected
  energy caught it.
- On C₂, whose ground state is **doubly degenerate**, the projected energy drifted
  5.6σ *below* the variational minimum while the shift stayed within 1σ. Any
  mixture of degenerate eigenstates is itself an eigenstate at the same energy, so
  the dynamics apply **no restoring force** within the manifold and the population
  random-walks between partners, starving the anchor. Nothing was unstable; the
  estimator was measuring the wrong thing. Counter-intuitively, **longer
  equilibration made it worse** — more time to converge is also more time to drift.

Planck therefore warns on reference drift and re-anchors the projection onto the
largest-weight determinant once, at the end of equilibration.

### Choosing the Reference

The projected energy anchors on \(|D_0\rangle\), so a poor choice inflates its
variance. The reference must be the determinant of **lowest diagonal energy**, and
that is *not* the one occupying the lowest-index orbitals: on N₂/STO-3G the Aufbau
determinant is `0xbf` — orbitals [0,1,2,3,4,5,**7**] — because MO 6 lies above
MO 7 in the converged SCF ordering.

Planck finds it by minimizing `ops.diagonal` over single occupied→virtual swaps,
using the **same** `slater_condon_element` the propagator uses, so the reference
cannot disagree with the Hamiltonian being sampled.

### Error Bars: Why the Naive One Is Wrong

Successive iterations are **highly correlated** — the population changes only
slightly per step — so the naive standard error \(\sigma/\sqrt{n}\) understates the
true uncertainty by up to 6.6×, measured. Planck uses a Flyvbjerg–Petersen
**blocking analysis**: repeatedly average adjacent pairs and watch the estimated
error until it plateaus, taking the largest value across blocking levels
(conservative by construction — an overestimate fails a gate loudly, an
underestimate passes one silently).

### The Initiator Approximation

At low walker density, spawns onto empty determinants are mostly noise that
annihilation has no partner to cancel. The **initiator** rule allows a spawn onto
an *unoccupied* determinant only from a parent whose weight exceeds a threshold
\(n_{\text{add}}\). This is a *biased* approximation, controlled by taking
\(n_{\text{add}} \to 0\) or the population to infinity — so a run validating
against an exact answer must switch it off.

### Where It Lives

| Concern | Location |
|---|---|
| Walker map, RNG, excitation generator, propagators, estimators | `src/post_hf/ci/fciqmc.{h,cpp}` |
| Driver, input keywords, diagnostics | `src/post_hf/fciqmc_driver.cpp` |
| Shared integral transform (`build_fixed_orbital_ci_setup`) | `src/post_hf/fci.cpp` |
| Slater–Condon matrix elements | `src/post_hf/ci/ci.cpp` |

The integral transform was **extracted** from `run_fci` rather than copied, and
both paths call it. The Hamiltonian callbacks wrap the same
`slater_condon_element`. The two paths therefore cannot disagree about the
*Hamiltonian* — only about how they solve it, which is what makes a disagreement
on a larger system attributable to sampling rather than plumbing.

Run it with `correlation fciqmc`; thirteen `fciqmc_*` keywords control walkers,
timestep, shift damping/restoring/interval, granularity, equilibration, steps,
spawn attempts, low-weight sampling, profiling, initiator, and the seed. The seed is
user-visible on purpose: fixed-seed reproducibility is a contract, and it is
worthless if the seed cannot be pinned from the input.

### Validating a Stochastic Method

Planck's regression suite is built on exact comparison — 161 `metric_close`
assertions, the tightest at 1e-9, and every recent performance change gated on
*bitwise* identity. An FCIQMC energy is a mean with an error bar and cannot be
gated that way. The suite therefore gained:

- `metric_within_sigma`, asserting a value lies within *N* of its own blocked
  error bar;
- a blocking analysis validated against synthetic AR(1) series with a *known*
  autocorrelation time — never against real output, since an analysis that
  under-reports σ makes every downstream gate pass;
- fixed-seed reproducibility, proven to **fail** on an injected seed perturbation
  before being trusted. An RNG that advances normally but *ignores its seed*
  passes every statistical check — means, variance, \(1/\sqrt{n}\) scaling — and
  is caught only by "different seeds must give different trajectories."

On N₂/STO-3G against exact FCI \(-107.6529998854\), both estimators agree within
half a sigma at 0.69 walkers per determinant — a genuine sample rather than
coverage of the space.

**One structural decision worth recording:** every parallel path in Planck is
bitwise thread-count invariant, and FCIQMC keeps that property rather than taking
an exception. Partitioning the *parents* by `hash(parent) % kBins` and merging in
fixed bin order makes the result independent of the order threads visit parents.
Binning by the *child* is not sufficient — it fixes which accumulator receives a
spawn, but not the order arrivals reach it. **The partition must be over the
work, not the output.**

### Relationship to FCI

FCIQMC and FCI solve the *same* eigenvalue problem in the *same* determinant
space, and in Planck they share the same integrals and matrix elements. They
differ only in the solver: FCI diagonalizes with Davidson and returns an exact
number; FCIQMC samples and returns a distribution.

That makes the comparison unusually sharp. Where FCI is affordable, it is the
reference; where it is not, FCIQMC is the only route to the same answer. The
crossover in Planck sits near \(n_{\text{act}} \approx 13\).

---

## 19. CASSCF and RASSCF

### Motivation

Hartree-Fock fails near bond breaking, in transition metal chemistry, and
wherever a single Slater determinant is qualitatively wrong. CASSCF (Complete
Active Space SCF) partitions orbitals into:

- **inactive** — doubly occupied, excluded from CI
- **active** — partially occupied, included in CI
- **virtual** — unoccupied, excluded from CI

The wavefunction is a full CI expansion within the active space — i.e. an FCI
(§17) restricted to the active orbitals, with the orbitals themselves optimized:

\[
|\Psi_{CASSCF}\rangle = \sum_I c_I |D_I\rangle
\]

where \(|D_I\rangle\) ranges over all Slater determinants formed by distributing
the active electrons among the active orbitals.

### Reference Choice: RHF or ROHF

The MCSCF loop is launched from a converged SCF reference and reads its MO
coefficients directly. Planck accepts **either an RHF or an ROHF reference**.
The key observation is that ROHF stores a *single* common set of spatial
orbitals shared by both spin channels (`alpha.mo_coefficients ==
beta.mo_coefficients`), exactly like RHF — so the active-space integral
transform and the CI engine consume it unchanged. The reference type only
decides *which* orbitals seed the optimization, not the structure of the
determinant space.

There is one physical condition. The inactive core is treated as **closed,
doubly occupied** (its density enters the core Fock as \(2\,\mathbf C_{core}
\mathbf C_{core}^\top\) in `build_inactive_fock_mo`, and `compute_core_energy`
assumes paired occupation). For an open-shell molecule this means **all
unpaired electrons must lie inside the active space**, so the inactive block
carries no net spin. Planck enforces this with a parity check: the number of
non-active electrons, \(n_{elec} - n_{act\,elec}\), must be even. When it is, the
core is genuinely paired and the closed-shell core machinery is exact; when it
is not, the run is rejected rather than silently using a wrong core.

All spin polarization is then carried by the active space. The requested
multiplicity fixes the active-space \(S_z\) sector through

\[
n_\alpha^{act} = \frac{n_{act\,elec} + (2S)}{2}, \qquad
n_\beta^{act} = n_{act\,elec} - n_\alpha^{act},
\]

so \(n_\alpha^{act} - n_\beta^{act} = 2S = \text{mult} - 1\). Because the active
CI is a *full* CI, it spans every spin state reachable in that \(S_z\) sector and
returns the variationally lowest root there. A spin-polarized (open) inactive
core — distinct \(\alpha\)/\(\beta\) core orbitals — is **not** supported and stays
rejected; that would require a genuinely unrestricted core Fock and core-energy
treatment. RASSCF shares all of this reference handling, since its RAS
constraints act only on the active-space determinant strings.

### Determinant Representation

Each determinant is stored as a pair of 64-bit integers (one per spin), where
bit \(k\) indicates occupation of active orbital \(k\). These `CIString = uint64_t`
bitmasks allow efficient generation of all \(\binom{n_{act}}{n_\alpha}\) alpha
strings and \(\binom{n_{act}}{n_\beta}\) beta strings via Gosper's algorithm
(which enumerates all integers with exactly \(k\) set bits in ascending order).

### CI Hamiltonian Matrix-Vector Product

The CI energy and gradient require the Hamiltonian acting on a CI vector,
\(\mathbf H \mathbf c\). Matrix elements between determinants \(|D_I\rangle\)
and \(|D_J\rangle\) are evaluated using Slater-Condon rules:

- **Zero excitation** (\(|D_I\rangle = |D_J\rangle\)):
  \(H_{II} = \sum_i h_{ii} + \frac{1}{2}\sum_{ij}(2J_{ij} - K_{ij})\) over occupied active MOs

- **Single excitation** (\(|D_I\rangle\) and \(|D_J\rangle\) differ by one orbital):
  \(H_{IJ} = \langle I|\hat h|J\rangle \pm \text{exchange terms}\)

- **Double excitation**: pure two-electron term involving \((ij|kl)\)

For large active spaces, the CI problem is solved iteratively using the
**Davidson algorithm**: build a small Krylov subspace, diagonalize the projected
Hamiltonian, and extend until convergence. For smaller spaces, full
diagonalization via Eigen is used.

### Reduced Density Matrices

The orbital gradient requires the one- and two-particle reduced density matrices
(RDMs) of the CI wavefunction.

**1-RDM**:
\[
D_{pq} = \langle \Psi | \hat a^\dagger_p \hat a_q | \Psi \rangle
= \sum_{IJ} c_I c_J \langle D_I | \hat a^\dagger_p \hat a_q | D_J \rangle
\]

**2-RDM**:
\[
d_{pqrs} = \langle \Psi | \hat a^\dagger_p \hat a^\dagger_r \hat a_s \hat a_q | \Psi \rangle
\]

These are assembled in `compute_1rdm` and `compute_2rdm` by looping over string
pairs and applying creation/annihilation operators via bitmask arithmetic.

### Orbital Gradient and Generalized Fock Matrix

The CASSCF orbital gradient \(\mathbf g = \partial E / \partial \boldsymbol\kappa\)
with respect to orbital rotation parameters \(\kappa_{pq}\) is:

\[
g_{pq} = 2(F^{gen}_{pq} - F^{gen}_{qp})
\]

where the generalized Fock matrix is:

\[
F^{gen}_{pq} = \sum_r h_{pr} D_{rq} + \sum_{rst} (pr|st) d_{qrst}
\]

This is computed via two AO→MO half-transformations of the four-index integral
tensor contracted with the 2-RDM.

For the CASSCF orbital-gradient and response path, Planck also builds and caches
a mixed-basis four-index tensor with one full-space MO leg and three active-space
legs:

\[
\text{puvw}[p,u,v,w] = (p\,u|v\,w)
\]

It is stored row-major as `(p,u,v,w)`, so each fixed-`p` slab is one
contiguous block of length \(n_{\text{act}}^3\), the layout the Q-matrix
contraction wants. On the dense-integral path it is not transformed from the
AO tensor directly: it is a cheap contraction of the half-transformed
integrals \(H\) described below, as are the all-active \((tu|vw)\) and the Fock
matrices. The RI path builds it with `build_active_integral_cache(...)` from
the density-fitted factors.

### Orbital Update: Augmented-Hessian Step and Cayley Transform

Orbital rotations are parameterized by an antisymmetric matrix \(\mathbf \kappa\)
and applied as a unitary transformation via the Cayley map:

\[
\mathbf C_{\text{new}} = \mathbf C_{\text{old}}
\left(\mathbf I - \frac{\boldsymbol\kappa}{2}\right)^{-1}
\left(\mathbf I + \frac{\boldsymbol\kappa}{2}\right)
\]

This approximates \(\mathbf C_{\text{old}}\,e^{\boldsymbol\kappa}\) to second order without
computing a matrix exponential. After the Cayley step, a Löwdin symmetric
re-orthogonalization restores exact S-orthonormality in the AO metric.

The rotation \(\boldsymbol\kappa\) comes from a Newton step on the
**CI-relaxed orbital Hessian**: the curvature of the energy when the CI vector
is re-optimized for every trial rotation, not held fixed.

**Fixed-CI part.** With \(\mathbf C(\epsilon) = \mathbf C(\mathbf I + \epsilon\mathbf R)\),
every MO-basis matrix moves as \(d\mathbf X_{\text{mo}} = \mathbf R^T\mathbf X_{\text{mo}}
+ \mathbf X_{\text{mo}}\mathbf R + \mathbf C^T d\mathbf X_{\text{ao}}\mathbf C\), and the
core and active densities move as \(d\mathbf D = \mathbf C(\mathbf R\mathbf P + \mathbf P\mathbf R^T)\mathbf C^T\).
So the Hessian-vector product \(\mathbf A\mathbf R\) is the orbital gradient
evaluated on the derivatives of \(F^I\), \(F^A\) and \(Q\). The AO parts need two
Fock builds, \(\mathbf G[d\mathbf D_c]\) and \(\mathbf G[d\mathbf D_a]\);
\(dQ\) uses a per-macro intermediate built from \((pa|vw)\) and \((pu|aw)\);
both come from the half-transformed integrals \(H\) below (its last index
already runs over the active orbitals), so they need no pass over the full
tensor either.

**These Fock builds never touch the full tensor.** Every density a product
needs is low rank in a fixed basis: \(d\mathbf D_c = \mathbf X\mathbf Y^T +
\mathbf Y\mathbf X^T\) with \(\mathbf X = \mathbf C_{\text{core}}\) and
\(\mathbf Y = 2\mathbf C\mathbf R_{:,\text{core}}\), \(d\mathbf D_a\) likewise with
\(\mathbf X = \mathbf C_{\text{act}}\), \(\mathbf Y = \mathbf C\mathbf
R_{:,\text{act}}\boldsymbol\gamma\), and the CI-response density below with
\(\mathbf Y = \tfrac12\mathbf C_{\text{act}}\boldsymbol\gamma_1\). With the
half-transformed integrals \(H[\mu,\nu,\lambda,i] = (\mu\nu|\lambda i)\), \(i\) over the
core and active orbitals, built once per energy evaluation at that
evaluation's orbitals (`OccupiedHalfTransform`, one pass over the tensor), the
ERI permutation symmetry gives

\[
J_{\mu\nu} = 2\sum_{\lambda i} H[\mu,\nu,\lambda,i]\,Y_{\lambda i},\qquad
K = T + T^T,\quad T_{\mu\nu} = \sum_{\lambda i} Y_{\lambda i}\,H[\mu,\lambda,\nu,i],
\]

and \(\mathbf G = \mathbf J - \tfrac12\mathbf K\): \(O(n_b^3 n_{\text{occ}})\) per
density instead of a pass over the \(n_b^4\) tensor
(`occupied_two_electron_ao`). One pass over \(H\) forms both \(J\) and \(T\): the
contiguous block \(H[\mu,a,:,:]\) gives \(J_{\mu a}\) and adds to every
\(T_{\mu\nu}\). The mixed blocks \((tu|vw)\), \((pu|vw)\), \((pa|vw)\) and
\((pu|aw)\) are three \(O(n_b^3 n_{\text{act}}^2)\) contractions of \(H\) each
(`transform_occupied_half`), provided the leg paired with \(H\)'s active
index is contracted first; the other order costs \(O(n_b^4 n_{\text{act}})\)
again. PySCF's in-core CASSCF uses the same idea
through its `ppaa`/`papa` blocks. This is `analytic_g_action` in `orbital.cpp`.
The older central finite
difference of two gradient rebuilds is kept only as the test oracle and for
the RI path.

**CI relaxation.** For each root, the trial rotation drives a first-order CI
response \(c_1\) (`solve_ci_response_davidson`) from the exact right-hand side
\(\partial H/\partial\kappa\, c_0\). That includes the change of
\(h_{\text{eff}} = F^I_{\text{act}}\) through the core density, \((\mathbf C^T
\mathbf G[d\mathbf D_c]\mathbf C)_{\text{act}}\). \(c_1\) feeds back into the orbital
gradient through both its 2-RDM response (\(Q_1\)) and its 1-RDM response
(through \(F^A\) and \(\gamma_1 F^I\)). Drop either term and the coupled
Hessian no longer matches a finite difference of the fully re-solved gradient;
with both it agrees to \(10^{-9}\).

**Solving \(\mathbf H\boldsymbol\kappa = -\mathbf g\) without building \(\mathbf H\).**
A dense build needs one product per orbital pair (142 at water/cc-pVTZ,
418 without symmetry), each with its own CI response solve. So
`solve_orbital_action_system` (`response.cpp`) runs a preconditioned subspace
(Davidson-style) Newton solve instead:

- the subspace grows by the residual divided by the diagonal orbital Hessian;
- inside it, the step uses the same recipe a dense solve would: eigenvalues
  below \(10^{-4}\) are floored before inversion;
- it stops when the residual *outside* the subspace meets an inexact-Newton
  forcing term, \(\|r_\perp\| \le \min(0.1, \sqrt{\|g\|})\,\|g\|\). The residual
  inside the subspace is the deliberate floor modification and never vanishes
  once a mode is clamped, so it must not be tested;
- **its second vector is a fixed generic seed, not a residual.** A Krylov space
  grown from \(\mathbf g\) can never contain a negative-curvature mode that
  \(\mathbf g\) is orthogonal to, which is exactly the mode needed to leave a
  saddle (see below).

With the low-rank Fock builds above, water/cc-pVTZ C1 went from 51.8 s
(dense) to 1.9 s at the same energy (PySCF: 2.3 s). Each energy evaluation
reads the full tensor once (to build \(H\)), and the accepted evaluation's
\(H\) is reused by the next macroiteration's Hessian.

**Step control.** The step is scaled to a trust radius `trust_rot`
(element-wise, and \(4\times\) that in the Frobenius norm). The radius follows
the ratio of the actual energy change to the model's prediction
\(\mathbf g\cdot\mathbf s + \tfrac12\mathbf s\cdot\mathbf H\mathbf s\): it doubles
(up to \(5\times\) `mcscf_max_rot`) when the ratio is \(\ge 0.75\) and the step
hit the radius, shrinks \(4\times\) when it is \(< 0.25\), and halves when no step
is accepted. The level shift stays at \(10^{-3}\) unless steps are rejected.
Because the model is exact, the ratio sits at 0.9–1.3 and the radius rarely
binds; a fixed 0.2 cap plus a decaying 0.2 level shift (both tuned for an
approximate Hessian) had halved the convergence rate.

### Macro-Iteration Structure

The full CASSCF macro-iteration (one pass of `run_casscf`):

1. Build the half-transformed integrals \(H = (\mu\nu|\lambda i)\) at the current
   orbitals: the only pass over the AO tensor (dense-integral path).
2. From \(H\): the inactive Fock \(F^I\) (so \(h_{\text{eff}}\)), the all-active
   integrals \((tu|vw)\), and the mixed `puvw` cache.
3. Solve CI eigenproblem to get \(\{c_I^{(r)}\}\) and \(\{E_{CI}^{(r)}\}\) for all roots;
   reorder roots by maximum CI-vector overlap to prevent state flipping
4. Compute per-root 1-RDM and 2-RDM; form state-averaged \(\bar{\gamma}\) and
   \(\bar{\Gamma}\) weighted by the SA weights
5. Compute the active Fock \(F^A\) (from \(H\)), the Q matrix, and the orbital
   gradient \(\mathbf g\)
6. Solve for the orbital step on the CI-relaxed Hessian (matrix-free
   subspace solve, above). Each Hessian product carries an
   `OrbitalHessianContext` (pointers to \(\mathbf C\), overlap, core
   Hamiltonian, AO ERIs and the frozen RDMs) and solves each root's CI response
   to the trial rotation.
7. Evaluate the coupled Newton step at full scale and take it if it lowers
   the energy (and does not hurt the gradient, or lowers the merit
   \(m = E_{\text{CAS}} + 0.1\,\|\mathbf g\|^2\)). Only if it does not, score the
   other candidates (an augmented-Hessian step, a gradient step, and under
   stagnation a diagonal step and single-pair probes) at seven scales each and
   keep the lowest merit.
8. Apply the accepted \(\boldsymbol\kappa\) via the Cayley transform followed by
   Löwdin re-orthogonalization: \(\mathbf C \leftarrow \mathbf C\,\mathbf U\)
9. Check convergence: \(\|\mathbf g\| < \epsilon_{\text{grad}}\) and
   \(|\Delta E| < \epsilon_E\)

Every threaded loop in this path writes disjoint outputs (rows of \(H\), \(J\),
\(T\), or slabs of a transform) and sums each element in a fixed order, and the
1- and 2-RDM builds bin their partial sums by task index and add the bins in a
fixed order. So a CASSCF run is bitwise identical at any thread count; a
regression pair (`water_casscf44_c1_ccpvdz_threads1/4`) holds it there.
Merging per-thread partials under `omp critical` instead had made C1 energies
wander by \(10^{-9}\) between identical runs.

Why each of these choices was needed, with the measurements and the
approaches that did not work, is in `docs/CASSCF_PERFORMANCE.md`.

### State-Averaged CASSCF

When `nroots > 1`, the driver performs **state-averaged CASSCF** (SA-CASSCF).
Per-root CI vectors \(\{c^{(r)}_I\}\), energies \(E^{(r)}\), 1-RDMs \(\gamma^{(r)}\),
and 2-RDMs \(\Gamma^{(r)}\) are computed independently, then combined as weighted
averages before building the orbital gradient:

\[
\bar{\gamma}_{pq} = \sum_r w_r \gamma^{(r)}_{pq},\quad
\bar{\Gamma}_{pqrs} = \sum_r w_r \Gamma^{(r)}_{pqrs}
\]

with user-specified weights \(w_r\) (equal weights by default). The reported
total energy is the SA energy \(E_{\text{SA}} = \sum_r w_r E^{(r)}\). Root
identities are tracked across macro-iterations using maximum CI-vector overlap
with a Hungarian maximum-weight assignment so that SA weights remain attached to
the same physical states even when roots cross in energy.

Each root carries a `StateSpecificData` record through the macro loop that holds
that root's CI vector, energy, 1-RDM, 2-RDM, active Fock contribution, Q
contribution, orbital gradient, CI-response data, first-order 2-RDM, Q1
contribution, and CI-driven orbital correction. The state-averaged quantities
\(\bar{\gamma}\), \(\bar{\Gamma}\), \(F^A\), and \(\mathbf g_{\text{orb}}\) are
rebuilt as explicit weighted sums of those per-root records rather than being
formed from early-averaged inputs. The CI-response RHS is built analytically from active-space Hamiltonian derivatives
(`ResponseRHSMode::ExactActiveSpaceOrbitalDerivative`). The one-body derivative is
the active-active block of the full MO-basis commutator \([F^I, \boldsymbol\kappa]\)
(corrected from an earlier active-only formula that missed core↔active and
active↔virtual coupling). The two-body derivative includes both the active-active
sub-block rotation and the inter-subspace contributions — rotations that mix
non-active orbitals into or out of the active space — accumulated via the cached
row-major `(p,u,v,w)` tensor (`ActiveIntegralCache::puvw`). The corresponding
Q-matrix contraction is implemented as a dot product between contiguous
\(n_{\text{act}}^3\) slabs from `puvw` and the state-specific
\(\Gamma[t,u,v,w]\) block, which keeps the hot contraction path simple and
cache-friendly. The older
commutator-only shortcut is available only via the `mcscf_debug_commutator_rhs`
debug flag.

### Convergence and Robustness

The orbital macro-step uses **merit-function-based step selection** as a
safety net (step 7 above): each candidate is checked by a full CASSCF energy
evaluation. With an exact Newton model the Newton step almost always passes
at full scale, so a macroiteration costs two energy evaluations; scoring every
candidate at every scale had cost 22.

When repeated macro-iterations accept only negligibly small steps without
reducing the true orbital gradient (stagnation), the driver switches to direct
orbital-gradient probe steps and single-pair directional probes, letting the
exact CASSCF energy screen pick the productive rotations.

#### Saddles that the gradient cannot see (water SA-2, OH)

The water CAS(4,4)/STO-3G SA-2 case is a useful teaching example because it
has a stationary point that is **not** a minimum:

- **A saddle** at `-74.7751377977 Eh`. The CI-relaxed Hessian there has one
  negative eigenvalue (about \(-0.06\)), along a symmetry-breaking mode.
- **The minimum** at `-74.7877864783 Eh` (lowest eigenvalue \(+2.5\times10^{-2}\)),
  which is also PySCF's SAD-start answer.

The trap is that the gradient is *exactly* orthogonal to the negative mode
(\(|\mathbf g\cdot\mathbf v_0| \sim 10^{-16}\)): the input runs with symmetry
off, but the starting orbitals are still symmetric, and a symmetric gradient
has no component along a symmetry-breaking direction. So the gradient alone
never points off the saddle. A Newton step does, but only through roundoff:
the \(10^{-4}\) eigenvalue floor multiplies that \(10^{-16}\) component by
\(10^4\) per macroiteration until it is large enough to descend. Both Planck and
PySCF leave such saddles this way, which is why **which stationary point a
symmetric start reaches is set by roundoff along a zero-gradient mode**.

Two consequences for the code:

- **A Krylov solver started from \(\mathbf g\) cannot leave.** Its subspace is
  built from \(\mathbf g\) and \(\mathbf H\) applied to it, so it never contains
  \(\mathbf v_0\), never sees the negative eigenvalue, and has nothing to
  amplify. That is why the matrix-free solve takes one fixed generic seed
  vector as well. With it, the solve sees the same negative mode a dense
  solve sees and leaves the saddle the same way.
- **References can be saddles.** Before the exact relaxed Hessian, Planck
  stayed on the water SA-2 saddle from both hcore and SAD starts, and the
  regression pinned it. Doublet OH CAS(5,4) (`oh_casscf_rohf_sto3g`) had the
  same problem: the pinned `-74.3854277` has one negative eigenvalue
  (\(-3.8\times10^{-3}\)) and PySCF at tight tolerance reaches `-74.3867176`. Both
  references were re-pinned to the minimum. Suppressing the escape instead
  (dropping clamped modes the gradient does not touch) was tried; it kept
  the saddles but sent three other inputs, including C1 water/cc-pVDZ, where
  PySCF itself escapes, to the wrong answer.

Separately, `mcscf_accept_uphill` (with cap `mcscf_uphill_max_eh`) lets the
optimizer accept a bounded uphill step. In state averaging the weighted
gradient \(g_{\mathrm{SA}}=\sum_r w_r g_r\) can vanish while each root's gradient
does not, and a small uphill move in \(E_{\mathrm{SA}}\) is sometimes the way
across. The uphill fixture `water_cas44_sto3g_sa2_sad_uphill.hfinp` keeps that
path gated; it lands at `-74.7877864784 Eh` like the default starts.

**Acceptance has to ignore noise.** For a while the uphill fixture reached
the deeper basin by luck. Both trajectories reach the upper plateau, where
\(g_{\mathrm{SA}}\approx 10^{-10}\). The next decision rested on energy and
gradient changes of about \(10^{-14}\). If the selector accepted a
\(2\times10^{-11}\) step because it lowered \(g_{\mathrm{SA}}\) from
\(1.56\times10^{-10}\) to \(1.27\times10^{-10}\), the plateau exit fired and
the run stayed in the upper basin. If it rejected every candidate, the
stagnation probes ran and the uphill pass escaped. Unrelated inputs flipped
the outcome: `diis_dim` 6 and 10 stayed up while 7 escaped, and so did the
choice of integral engine, although the engines agree to \(10^{-15}\). Two
rules make it deterministic:

- A gradient-only improvement counts only while \(g_{\mathrm{SA}}\) is above
  `tol_mcscf_grad`. Below that, a "better" gradient is noise.
- The plateau exit treats "no step taken" as flat, as it does a micro step.
  Under `mcscf_accept_uphill` it also requires that the escape probes were
  offered in that macroiteration and none was taken, so the run cannot
  declare the upper plateau converged before it has tried to leave.

The same input now lands at \(-74.7877864784\) Eh under all seven variations
that used to flip it (three `diis_dim` values, an hcore guess, and three
engines).

The CI density matrices (1-RDM and 2-RDM) are built using exact
creation/annihilation operators in the spin-orbital determinant basis with a
determinant lookup table, ensuring the CI eigenvalue, density matrices, and
reconstructed energy are mutually consistent for all active-space sizes.

At convergence, the active-space 1-RDM is diagonalized to yield **natural
orbitals** with occupation numbers reported in descending order
(`calc._results.cas_natural_occupations`).

Validation energies (RHF/STO-3G geometry unless noted):

| System | Active space | Basis | E(CASSCF) / Eh |
|---|---|---|---|
| H₂ | CAS(2,2) | STO-3G | −1.1372744062 |
| H₂O | CAS(2,2) | STO-3G | −74.9641865744 |
| H₂O | CAS(4,4) | STO-3G | −75.9851092026 |
| H₂O | CAS(4,4) | 6-31G | −75.5497490402 |
| H₂O | CAS(4,4) | cc-pVDZ | −75.6045806122 |
| C₂H₄ (90° twist) | CAS(2,2) | 3-21G | −77.5145223871 |
| C₂H₄ (90° twist) | CAS(2,2) | cc-pVDZ | −77.9524855977 |

### Twisted Ethylene: A Canonical CASSCF Example

Twisted ethylene at 90° C–C torsion is the prototypical system for which a
single Slater determinant is qualitatively wrong.

**Physical picture.** In planar ethylene the π system is described well by a
single HF configuration. When the two CH₂ groups are twisted 90° relative to
each other, the p-orbitals on the two carbons become orthogonal, breaking the
π overlap entirely. The result is a **biradical**: two electrons that once
formed a π bond now occupy one orbital on each carbon with nearly equal
probability. Neither a closed-shell configuration (both on one center) nor an
open-shell singlet (one on each, wrong spin pairing) captures this correctly
alone. The true ground state is a 50/50 mixture:

\[
|\Psi_0\rangle \approx \frac{1}{\sqrt{2}}\bigl(|\pi^2\rangle - |\pi^{*2}\rangle\bigr)
\]

The first excited singlet \(S_1\) is the complementary combination:

\[
|\Psi_1\rangle \approx \frac{1}{\sqrt{2}}\bigl(|\pi^2\rangle + |\pi^{*2}\rangle\bigr)
\]

At exactly 90° twist these two states are nearly degenerate (the splitting is
small and purely two-electron in origin), making this a strong-correlation
problem where the HF reference energy is far from the true energy and the
perturbation-theory expansion is unreliable.

**Active space selection.** The minimum correct active space is CAS(2,2): the
two electrons that formed the π bond, in the two orbitals that span the π/π\*
manifold. After optimization the two active natural orbitals have occupation
numbers near 1.0 each, confirming the biradical character. For a more complete
treatment one can include the σ/σ\* C–C bond (CAS(4,4)) or add the CH σ
manifold, but CAS(2,2) already recovers the qualitative physics.

**Geometry.** The test inputs use a C–C bond length of 1.339 Å (near the
experimental double-bond length) with the left CH₂ plane in the \(xy\) plane
and the right CH₂ plane in the \(xz\) plane, giving exactly 90° twist:

```
C    -0.669500    0.000000    0.000000
C     0.669500    0.000000    0.000000
H    -1.233698    0.927942    0.000000   ← left CH₂ in xy plane
H    -1.233698   -0.927942    0.000000
H     1.233698    0.000000    0.927942   ← right CH₂ in xz plane
H     1.233698    0.000000   -0.927942
```

The point-group symmetry is D₂d. At 90° twist the molecule gains an S₄
improper rotation axis along C–C and two σd mirror planes that bisect the
H–C–H angles, in addition to the three C₂ axes. The two active orbitals
transform as different irreps of D₂d, which is why the biradical wavefunctions
are even and odd combinations rather than simple MO products.

**Input example** (`tests/benchmarks/casscf/pyscf_reference/ethylene_casscf_321g.hfinp`):

```
%begin_scf
    scf_type    rhf
    correlation casscf
    nactele     2
    nactorb     2
    nroots      1
%end_scf
```

A two-root SA-CASSCF run (`nroots 2`) optimizes orbitals for an equal-weight
average of S₀ and S₁. Because the two roots are nearly degenerate at 90° twist,
the SA orbital optimization is the recommended approach when studying the
S₀/S₁ gap or the conical intersection seam.

**Significance as a test case.** Twisted ethylene serves two validation roles:

1. *Single-root correctness*: the CAS(2,2) single-point energy should match
   external codes (PySCF, ORCA) at the same geometry and basis.
2. *SA robustness*: a two-root run near degeneracy exercises root tracking,
   overlap-based Hungarian assignment, and the merit-function step selector
   under conditions where the state ordering can change between macro-iterations.

### RASSCF Extensions

RASSCF (Restricted Active Space SCF) partitions the active space into three
subspaces:

- **RAS1**: orbitals from which at most `max_holes` electrons may be removed
- **RAS2**: full CAS subspace (no restrictions)
- **RAS3**: orbitals into which at most `max_elec` electrons may be added

The same CI machinery is used, but the string generation enforces the
occupation restrictions via bitcount masks on the RAS1 and RAS3 blocks.

---

## 20. Geometry Optimization

### L-BFGS (Cartesian Coordinates)

Cartesian L-BFGS minimizes \(E(\mathbf x)\) where \(\mathbf x \in \mathbb{R}^{3N}\) is
the flattened nuclear coordinate vector. The quasi-Newton update direction is:

\[
\mathbf p_k = -\mathbf H_k^{-1} \mathbf g_k
\]

L-BFGS avoids forming the approximate inverse Hessian \(\mathbf H_k^{-1}\)
explicitly. Instead it stores \(m\) recent displacement-gradient pairs
\(\{(\mathbf s_j, \mathbf y_j)\}\) where:

\[
\mathbf s_j = \mathbf x_{j+1} - \mathbf x_j,\quad
\mathbf y_j = \mathbf g_{j+1} - \mathbf g_j
\]

The matrix-vector product \(\mathbf H_k^{-1} \mathbf g_k\) is computed via the
two-loop recursion (Nocedal, 1980) in \(O(m \cdot 3N)\) operations, where
\(m\) (default 10 in `_geomopt_lbfgs_m`) is the history size.

A **Wolfe line search** (both sufficient-decrease and curvature conditions)
ensures the step satisfies:

\[
E(\mathbf x_k + \alpha_k \mathbf p_k) \le E(\mathbf x_k) + c_1 \alpha_k \mathbf g_k^T \mathbf p_k
\quad \text{and} \quad
|\mathbf g(\mathbf x_k + \alpha_k \mathbf p_k)^T \mathbf p_k| \le c_2 |\mathbf g_k^T \mathbf p_k|
\]

### Z-Matrices and Internal Coordinates

Cartesian coordinates describe a molecule by listing one \((x, y, z)\) triple
per atom. They are easy to read into a program but a poor representation for
optimization. The total energy depends only on the *internal* arrangement of
the nuclei — bond distances, valence angles, and torsions — and is invariant
under any rigid translation or rotation of the whole molecule. Cartesian
coordinates carry six redundant degrees of freedom (three translations + three
rotations) that the energy is flat in, and they couple every chemically
meaningful change to several Cartesian components at once.

A **Z-matrix** is the classical alternative. It defines each atom relative to
atoms that have already been placed, using up to three primitive internal
coordinates:

| Atom index | Reference 1 | \(R\) | Reference 2 | \(\theta\) | Reference 3 | \(\phi\) |
|------------|-------------|-------|-------------|-----------|-------------|----------|
| 1 | — | — | — | — | — | — |
| 2 | 1 | \(R_{12}\) | — | — | — | — |
| 3 | 1 | \(R_{13}\) | 2 | \(\theta_{213}\) | — | — |
| 4 | 1 | \(R_{14}\) | 2 | \(\theta_{214}\) | 3 | \(\phi_{3214}\) |

Each non-first row contributes one bond, one angle, and one torsion. An
\(N\)-atom Z-matrix therefore uses exactly \(3N - 6\) primitives for \(N \ge 3\)
(and \(3N - 5\) for linear molecules), matching the number of true vibrational
degrees of freedom.

Three reasons internal coordinates are preferred for optimization:

1. **Curvature is more diagonal.** Bond stretches, valence bends, and
   torsions are nearly independent in a way that Cartesians are not. A
   diagonal model Hessian in internal coordinates is already a good
   approximation; the equivalent statement in Cartesians is dramatically
   worse.
2. **Translation and rotation are removed by construction.** No six-mode
   flat subspace polluting the Hessian, no need to project Eckart vectors
   out at every step.
3. **Step sizes are physically meaningful.** A 0.01 Bohr bond step and a
   1° angle step have units that match chemical intuition; a 0.01 Bohr step
   on a single Cartesian component does not.

The cost is a transformation layer: the SCF and the gradient still live in
Cartesians, so the optimizer must move information between the two
representations every iteration.

### Wilson's B-Matrix

Let \(\mathbf x \in \mathbb{R}^{3N}\) be the flat Cartesian coordinate vector
and \(\mathbf q \in \mathbb{R}^{n_q}\) be a chosen set of internal coordinates
(stretches, bends, torsions, …). The **Wilson B-matrix** is the Jacobian:

\[
B_{ki} \;=\; \frac{\partial q_k}{\partial x_i},
\qquad
d\mathbf q \;=\; \mathbf B \, d\mathbf x.
\]

\(\mathbf B\) is \(n_q \times 3N\). Each row \(\mathbf B_k\) lives in the
Cartesian space and depends on the current geometry — \(\mathbf B\) must be
rebuilt at every step. For a stretch \(R_{AB}\):

\[
\frac{\partial R_{AB}}{\partial \mathbf r_A} = \hat{\mathbf e}_{AB},
\qquad
\frac{\partial R_{AB}}{\partial \mathbf r_B} = -\hat{\mathbf e}_{AB},
\]

with \(\hat{\mathbf e}_{AB} = (\mathbf r_A - \mathbf r_B)/|\mathbf r_A -
\mathbf r_B|\). For a bend \(\theta_{ABC}\) and a torsion \(\phi_{ABCD}\) the
expressions are the standard Pulay/Bakken–Helgaker s-vectors.

**Transforming the gradient.** By the chain rule
\(\mathbf g^{\text{Cart}} = \mathbf B^T \mathbf g^{\text{int}}\), so the
gradient transforms *against* the Jacobian. When \(\mathbf B\) is square and
invertible we could read off \(\mathbf g^{\text{int}}\) directly. In the
redundant case (\(n_q > 3N - 6\)) \(\mathbf B\) has more rows than columns
and is rank-deficient; the correct expression goes through the
**Wilson G-matrix**

\[
\mathbf G \;=\; \mathbf B \mathbf B^T \in \mathbb{R}^{n_q \times n_q},
\]

which is symmetric positive semi-definite. Its Moore–Penrose pseudoinverse
\(\mathbf G^{+}\) projects onto the non-redundant subspace, and the
internal-coordinate gradient is

\[
\mathbf g^{\text{int}} \;=\; \mathbf G^{+} \mathbf B \, \mathbf g^{\text{Cart}}.
\]

**Transforming the Hessian.** Going from Cartesian to internal:

\[
\mathbf H^{\text{int}}
\;=\; \mathbf G^{+} \mathbf B
\bigl(\mathbf H^{\text{Cart}} - \mathbf K\bigr)
\mathbf B^T \mathbf G^{+},
\qquad
\mathbf K \;=\; \sum_k g^{\text{int}}_k \, \frac{\partial^2 q_k}{\partial \mathbf x\, \partial \mathbf x},
\]

where the second-derivative correction \(\mathbf K\) vanishes at a stationary
point. The reverse direction \(\mathbf H^{\text{Cart}} = \mathbf B^T
\mathbf H^{\text{int}} \mathbf B + \mathbf K'\) is used to seed Cartesian
solvers from a known internal-coordinate Hessian. A quasi-Newton optimizer
that maintains \(\mathbf H^{\text{int}}\) directly across iterations does
not need either transformation explicitly.

### Cartesian ↔ Z-Matrix Conversion

**Cartesian → Z-matrix (forward).** This direction is closed-form. Given
Cartesian coordinates and a chosen reference ordering, every Z-matrix entry
follows from one bond length, one valence angle, and one signed dihedral:

\[
R_{ij} = |\mathbf r_i - \mathbf r_j|,
\quad
\cos\theta_{ijk} = \frac{(\mathbf r_i - \mathbf r_j)\cdot(\mathbf r_k - \mathbf r_j)}
{|\mathbf r_i - \mathbf r_j|\,|\mathbf r_k - \mathbf r_j|},
\]

\[
\phi_{ijkl} \;=\; \operatorname{atan2}\!\Bigl(
\bigl[(\mathbf m \times \mathbf n)\cdot \hat{\mathbf b}_2\bigr],\;
\mathbf m \cdot \mathbf n
\Bigr),
\]

with \(\mathbf b_1 = \mathbf r_j - \mathbf r_i\), \(\mathbf b_2 =
\mathbf r_k - \mathbf r_j\), \(\mathbf b_3 = \mathbf r_l - \mathbf r_k\),
\(\mathbf m = \mathbf b_1 \times \mathbf b_2\), \(\mathbf n = \mathbf b_2
\times \mathbf b_3\).

**Cartesian ↔ internal (forward, redundant).** Same primitives as above, but
the *set* of internal coordinates is over-determined: a system with \(N\)
atoms has \(3N - 6\) vibrational degrees of freedom, while a chemically
complete redundant set typically has many more bonds, angles, and torsions.
The forward direction is still trivial — apply the primitive value formulas
to each row.

**Internal → Cartesian (back-transform).** This is the nontrivial direction.
Given a target \(\mathbf q_{\text{target}} = \mathbf q_0 + \Delta\mathbf q\)
we need a Cartesian geometry \(\mathbf x\) such that \(\mathbf q(\mathbf x)
= \mathbf q_{\text{target}}\). The relationship \(\Delta\mathbf q \approx
\mathbf B\,\Delta\mathbf x\) is only linear to first order. A
first-order step

\[
\Delta\mathbf x^{(0)} \;=\; \mathbf B^T \mathbf G^{+}\,\Delta\mathbf q
\]

(the minimum-norm Cartesian step consistent with the requested IC change) is
the natural starting guess. After applying it, the actual IC change
\(\mathbf q(\mathbf x_0 + \Delta\mathbf x^{(0)}) - \mathbf q_0\) generally
differs from \(\Delta\mathbf q\) by a residual that grows with the curvature
of the IC system (bends and torsions are nonlinear in Cartesians).

The standard fix is **Schlegel-style microiterations** (Schlegel, 1984): at
iteration \(m\), evaluate the residual \(\mathbf r^{(m)} = \Delta\mathbf q -
\bigl[\mathbf q(\mathbf x^{(m)}) - \mathbf q_0\bigr]\), build a fresh
\(\mathbf B(\mathbf x^{(m)})\), and apply the correction

\[
\mathbf x^{(m+1)} \;=\; \mathbf x^{(m)} + \mathbf B(\mathbf x^{(m)})^T
\,\mathbf G^{+}(\mathbf x^{(m)})\, \mathbf r^{(m)}.
\]

Torsion residuals are wrapped into \([-\pi, \pi]\) so that crossing the
branch cut does not appear as a spurious large displacement. Large IC steps
that fall outside the linear regime can fail to converge in microiterations;
the standard remedy is a smaller trust radius on \(\Delta\mathbf q\) supplied
by the outer optimizer.

### Planck-Specific Note: Generalized Internal Coordinates for Optimization

Planck uses **redundant primitive internal coordinates** with a Moore–Penrose
pseudoinverse, not *delocalized* internal coordinates. There is no SVD or
eigendecomposition of \(\mathbf G = \mathbf B\mathbf B^T\) into a
non-redundant basis of \(3N - 6\) eigenvector-combined coordinates (the
Baker / Bakken–Helgaker "delocalized internals" construction). Redundancy is
handled directly at the gradient-transformation step.

The coordinate system is built once at the start of `run_geomopt_ic`
(`src/opt/geomopt.cpp`) by `IntCoordSystem::build`
(`src/opt/intcoords.cpp:267-345`), which:

1. **Detects bonds** by a covalent-radius criterion. A pair \((i, j)\) is
   bonded if \(|\mathbf r_i - \mathbf r_j| < 1.3\,(r_{\text{cov}}(Z_i) +
   r_{\text{cov}}(Z_j))\). Covalent radii come from Alvarez (2008), hard-coded
   for \(Z \in [1, 36]\) with a 1.5 Å fallback above Kr
   (`covalent_radius_ang`, `src/opt/intcoords.cpp:13-58`).
2. **Adds one stretch per bond**.
3. **Adds every valence bend** A–B–C with B central and both A–B and B–C
   bonded, skipping near-linear angles outside \([5°, 175°]\).
4. **Adds every proper torsion** A–B–C–D about each bond B–C, with A bonded
   to B, D bonded to C, and both intermediate bends in \([5°, 175°]\).

No out-of-plane bends, no lattice/cell coordinates, no auxiliary "fragment
connection" bonds for disconnected systems. The result is typically larger
than \(3N - 6\); the pseudoinverse handles the redundancy.

The optimizer then maintains a BFGS Hessian directly in this redundant IC
space, so neither the Cartesian→internal nor the internal→Cartesian Hessian
transformation from §"Wilson's B-Matrix" is computed explicitly. Geometry
constraints (`%begin_constraints` Bond/Angle/Torsion constraints and frozen
atoms) are added through `IntCoordSystem::add_coord` (which deduplicates
against forward and reverse atom orderings), then enforced by zeroing the
constrained IC components of the gradient before the BFGS step
(`src/opt/geomopt.cpp`).

If the connectivity scan returns zero primitives — for example, a single
atom or an unbonded fragment pair too far apart for the covalent-radius
cutoff — the driver logs a warning and falls back to the Cartesian L-BFGS
optimizer (`src/opt/geomopt.cpp`).

**Code map for the IC machinery.**

| Concept (general theory) | Planck implementation |
|---|---|
| Primitive value formulas (§Cartesian ↔ Z-matrix) | `stretch_value`, `bend_value`, `torsion_value` — `src/opt/intcoords.cpp:68-164` |
| Full \(\mathbf q\) at current geometry | `IntCoordSystem::values` |
| Wilson s-vectors (B-matrix rows) | anonymous-namespace `stretch_brow`, `bend_brow`, `torsion_brow` in `src/opt/intcoords.cpp` |
| Full B-matrix | `IntCoordSystem::bmatrix` |
| \(\mathbf g^{\text{int}} = \mathbf G^{+} \mathbf B \mathbf g^{\text{Cart}}\) | `IntCoordSystem::cart_to_ic_grad` — `src/opt/intcoords.cpp:419-425` |
| Moore–Penrose pseudoinverse | `pinv_sym` — Jacobi SVD with relative tolerance \(10^{-8}\) times the largest singular value |
| Schlegel back-transform (first-order step + microiterations) | `IntCoordSystem::ic_to_cart_step` — `src/opt/intcoords.cpp:434-480`; up to 25 microiterations, early exit at residual norm \(< 10^{-10}\) |

### Planck-Specific Note: Permutation Invariance of the IC Representation

**As a *set* of primitives, yes. As an *ordered vector* \(\mathbf q\), no.**

The set of bonds, bends, and torsions that `IntCoordSystem::build` produces
depends only on geometry and on the covalent-radius bond criterion, both of
which are permutation-invariant: relabelling atoms shuffles which index
points where but does not change which pairs are within the bonding cutoff,
which bend triples have a bonded central atom, or which torsion quadruples
exist around a given bond. Each primitive's *value* is also invariant under
its own internal symmetry — stretches under \(A \leftrightarrow B\), bends
under \(A \leftrightarrow C\), torsions under the full reversal
\(ABCD \leftrightarrow DCBA\) (the cross products that define \(\mathbf m\)
and \(\mathbf n\) and the orientation axis \(\mathbf b_2\) all flip sign
together, leaving \(\phi\) unchanged). So as a *multiset of (primitive type,
value)* pairs, the IC representation is permutation-invariant.

The *ordering* of `IntCoordSystem::coords` is **not**, and Planck does not
canonicalize it. Two failures of strict invariance:

1. **Outer loop order.** Bonds are appended in the order produced by
   `for (i; ...; ++i) for (j = i+1; ...; ++j)` over the input atom indices
   (`src/opt/intcoords.cpp:283-295`). Bends are appended in the order
   produced by iterating `adj[B]` (`src/opt/intcoords.cpp:305-319`), and
   `adj[B]` itself is built by appending neighbors as the outer i,j scan
   discovers them. Torsions follow the same pattern over `adj[B]` and
   `adj[C]`. Permuting the input atoms therefore permutes the rows of
   \(\mathbf q\) and the rows of \(\mathbf B\) — even though the underlying
   set is the same.
2. **Per-primitive atom ordering.** A stretch is stored as `{i, j}` with
   \(i < j\) (a side effect of the upper-triangular bond scan), so bond
   orientation *is* canonical. A bend is stored as
   `{A, B, C}` with A and C in the order they appear in `adj[B]`; a torsion
   is stored as `{A, B, C, D}` with A from `adj[B]` and D from `adj[C]` in
   discovery order. The IC value is invariant under the legal reversals, so
   the *gradient* row \(\mathbf g^{\text{int}}_k\) is invariant; only the
   row position changes.

The downstream consequences are mild but real:

- The BFGS Hessian \(\mathbf H^{\text{int}}\) is a permutation of itself
  under input reordering — equivalent up to a permutation similarity
  \(\mathbf P \mathbf H^{\text{int}} \mathbf P^T\), not bitwise identical.
- The pseudoinverse \(\mathbf G^{+} = (\mathbf B \mathbf B^T)^{+}\) is
  computed via Jacobi SVD with a relative tolerance, so different row
  orderings can pick slightly different null-space cuts when singular
  values are at the tolerance boundary. In practice this produces
  energy-equivalent steps that differ by single-precision noise, not
  qualitatively different trajectories.
- The optimizer transcript (which IC was step-largest, which was the
  tightest converging primitive) depends on input atom order.

If bit-reproducible optimization trajectories across re-orderings are
required, the IC list would need a canonicalization pass — for example,
sorting bonds, bends, and torsions by a tuple of (type, sorted atom-index
tuple). Planck does not currently do this; the `add_coord` deduplicator
exists only to merge user-supplied constraint coordinates with the
automatically built set, not to canonicalize the build output.

### Internal Coordinate Optimization (BFGS)

A BFGS Hessian update is performed in the redundant internal-coordinate
space described above. The back-transformation from internal to Cartesian
steps uses the Schlegel microiterations of `ic_to_cart_step`. Geometry
constraints (fixed bonds, angles, dihedrals, frozen atoms) are enforced by
projecting out the constrained internal-coordinate contributions from the
gradient before the BFGS step.

Convergence criterion: maximum absolute gradient element
\(\max_i |\partial E / \partial X_i| < \epsilon_{grad}\) (default \(3 \times 10^{-4}\)
Ha/Bohr).

### Transition-State Search: Partitioned Rational-Function Optimization

A minimum has a positive-definite Hessian. A **transition state** is a
first-order saddle point: the gradient vanishes, and the Hessian has exactly
one negative eigenvalue. Its eigenvector is the reaction coordinate. A
minimizer cannot find one, because every step it takes lowers the energy.
`calculation tsopt` uses the **partitioned rational-function optimizer**
(P-RFO, Baker 1986): it maximizes along one Hessian eigenvector and minimizes
along all the others.

**The step.** Diagonalize the model Hessian, \(\mathbf H = \sum_i b_i\,
\mathbf u_i \mathbf u_i^{\mathsf T}\), and write the gradient in that basis,
\(F_i = \mathbf u_i^{\mathsf T}\mathbf g\). A Newton step,
\(h_i = -F_i/b_i\), already goes uphill along a mode with \(b_i < 0\), but it
heads for whichever stationary point the quadratic model has, and it blows up
where \(b_i \approx 0\). RFO replaces each \(b_i\) by \(b_i - \lambda\) with a
shift chosen from a small augmented eigenproblem:

- along the mode \(k\) being climbed, \(\lambda_p\) is the *upper* root of
  \(\begin{pmatrix} b_k & F_k \\ F_k & 0 \end{pmatrix}\),
  \(\lambda_p = \tfrac12 b_k + \tfrac12\sqrt{b_k^2 + 4F_k^2} \ge \max(b_k, 0)\);
- along the rest, \(\lambda_n\) is the *lowest* eigenvalue of the augmented
  Hessian of the remaining modes, which lies below every remaining \(b_i\).

Then

\[
h_k = -\frac{F_k}{b_k - \lambda_p}, \qquad
h_i = -\frac{F_i}{b_i - \lambda_n} \quad (i \neq k).
\]

The signs of the denominators are now fixed: along \(k\) the step always
climbs, along every other mode it always descends, whatever the current
curvature. Even a start with no negative eigenvalue at all climbs toward the
saddle. A mode with zero force gets no step, so a search that starts in a
symmetric geometry stays symmetric: the force along every
non-totally-symmetric mode is zero.

**Which mode to climb.** At the start, the lowest. After that, the
eigenvector with the largest overlap with the previous step's climbing mode,
*not* the lowest one. Near a saddle the order of the eigenvalues can change
from one step to the next, and following the lowest would switch reaction
coordinates in mid-search.

**The Hessian update.** The exact Hessian is computed once, at the start
(Planck's analytic Hessian under `hessian auto` for RHF, UHF, ROHF, RKS, and
UKS where supported, or the semi-numerical Hessian otherwise). After each step it is updated from the gradient change \(\mathbf
y\) along the step \(\mathbf s\). BFGS cannot be used here: it keeps the
Hessian positive definite, and so erases the negative eigenvalue the search
depends on. Planck uses **Bofill's update**, which mixes two updates that do
not enforce positivity. With \(\boldsymbol\xi = \mathbf y - \mathbf H\mathbf s\):

\[
\Delta\mathbf H_{\text{MS}} = \frac{\boldsymbol\xi\boldsymbol\xi^{\mathsf T}}{\boldsymbol\xi^{\mathsf T}\mathbf s},
\qquad
\Delta\mathbf H_{\text{PSB}} = \frac{\boldsymbol\xi\mathbf s^{\mathsf T} + \mathbf s\boldsymbol\xi^{\mathsf T}}{\mathbf s^{\mathsf T}\mathbf s}
 - \frac{(\boldsymbol\xi^{\mathsf T}\mathbf s)\,\mathbf s\mathbf s^{\mathsf T}}{(\mathbf s^{\mathsf T}\mathbf s)^2},
\]
\[
\mathbf H \leftarrow \mathbf H + \phi\,\Delta\mathbf H_{\text{MS}} + (1-\phi)\,\Delta\mathbf H_{\text{PSB}},
\qquad \phi = \frac{(\boldsymbol\xi^{\mathsf T}\mathbf s)^2}{(\boldsymbol\xi^{\mathsf T}\boldsymbol\xi)(\mathbf s^{\mathsf T}\mathbf s)}.
\]

Both parts satisfy the secant condition \(\mathbf H_{\text{new}}\mathbf s =
\mathbf y\). Murtagh–Sargent (symmetric rank one) is the better model of an
indefinite surface but divides by \(\boldsymbol\xi^{\mathsf T}\mathbf s\),
which can vanish. \(\phi\) shifts the weight to Powell's update exactly when
that happens. Written as \(\phi\,\Delta\mathbf H_{\text{MS}} =
(\boldsymbol\xi^{\mathsf T}\mathbf s)\,\boldsymbol\xi\boldsymbol\xi^{\mathsf
T}/[(\boldsymbol\xi^{\mathsf T}\boldsymbol\xi)(\mathbf s^{\mathsf T}\mathbf
s)]\), the product never divides by zero (`Opt::bofill_update`).

**Coordinates.** Planck steps in Cartesians, with translations and rotations
projected out (`Opt::internal_displacement_basis`, 3N−6 or 3N−5 internal
displacements). The exact Hessian is Cartesian. Moving it into the redundant
internal coordinates of the minimizer would need the second-derivative term
\(\mathbf K = \sum_q g_q\, \partial^2 q/\partial\mathbf x^2\) as well as the
B-matrix, and an iterative back-transform for every step.

**Trust radius and convergence.** The step is scaled to a trust radius, which
grows when the predicted energy change \(\mathbf g^{\mathsf T}\mathbf s +
\tfrac12\mathbf s^{\mathsf T}\mathbf H\mathbf s\) matches the actual one and
shrinks when it does not. The comparison is skipped once the predicted change
is below \(10^{-6}\) Eh: there the ratio is noise, and on HCN it collapsed the
radius from 0.1 to 0.0014 Bohr in the last few steps. The search converges
when the largest gradient component is below `geomopt_grad_tol` and the last
step's largest component below four times that (in Bohr).

**The final check.** A converged P-RFO search is a stationary point, but not
necessarily a first-order saddle. So `tsopt` ends with a frequency run and
refuses a result with zero or with two or more imaginary modes.

**Worked examples** (PySCF + geomeTRIC `transition=True` as the reference):

| Reaction | Steps | \(E_{\text{TS}}\) / Eh | Imaginary frequency |
|---|---|---|---|
| HCN ⇌ HNC, RHF/6-31G\* (Cs) | 7 | \(-92.7919534188\), equal | 1227.35i cm\(^{-1}\), equal |
| Vinyl alcohol → acetaldehyde, RHF/3-21G (C1) | 14 | within \(10^{-10}\) | 2512.60i cm\(^{-1}\), equal |
| The same, B3LYP/3-21G | 12 | \(4\times10^{-9}\) above geomeTRIC's | 2088.92i vs 2088.96i cm\(^{-1}\) |

Every other frequency agrees to 0.04 cm\(^{-1}\) or better. The vinyl alcohol
start has *two* imaginary modes: P-RFO climbs one and minimizes the other,
which is the case a minimizer started near a saddle cannot handle. In the
B3LYP case PySCF's energy at Planck's TS equals Planck's to \(10^{-10}\) Eh,
with a gradient of \(1.9\times10^{-6}\) Ha/Bohr on PySCF's own surface. The
\(4\times10^{-9}\) is the difference between two geometries that both
satisfy the convergence criterion, not between the two programs' energies.

### The Reaction Path: Intrinsic Reaction Coordinate (GS2)

A transition state says how high the barrier is, but not which minima it
joins. The **intrinsic reaction coordinate** (IRC, Fukui 1970) answers that: it
is the path of steepest descent from the saddle down to the minimum on each
side. `calculation irc` follows it from the input geometry; `calculation
tsirc` first runs `tsopt` and then follows it from the result, reusing the
TS frequency run's Hessian.

**Why mass-weighted coordinates.** "Steepest" depends on the metric. In plain
Cartesians a light hydrogen and a heavy carbon count the same, and the path
changes if you change units or coordinates. In **mass-weighted Cartesians**,
\(\mathbf x = \mathbf M^{1/2}\mathbf R\) (amu\(^{1/2}\)·Bohr), the
steepest-descent path is the one a classical system follows when it starts at
rest and its kinetic energy is drained at every instant. That makes the IRC a
property of the surface, not of the coordinates. The gradient and Hessian
transform as \(\mathbf g_x = \mathbf M^{-1/2}\mathbf g_R\) and \(\mathbf H_x =
\mathbf M^{-1/2}\mathbf H_R\mathbf M^{-1/2}\). The same mass-weighted Hessian
gives the frequencies. Translations and rotations (mass-weighted, about the
centre of mass) are projected out of every step
(`Opt::internal_displacement_basis` with masses).

**The first step.** At the saddle the gradient is zero, so it gives no
direction. The path leaves along the **imaginary mode** \(\mathbf v\), the
eigenvector of \(\mathbf H_x\) with the negative eigenvalue. The sign of an
eigenvector is arbitrary, so "forward" needs a rule. Planck's rule is that
forward is the direction in which \(\mathbf v\)'s largest-magnitude component
is positive, and the log names that component. The rule is fixed for a given
geometry in a given frame, so the same input always names the same direction
forward. It is not invariant under rotation: started from the same HCN TS in
geomeTRIC's orientation, Planck's forward goes to HNC; from its own `tsirc`
run, forward goes to HCN. `Opt::saddle_mode` checks that
there is exactly one imaginary frequency and applies the rule. The same
function is `tsopt`'s final check.

**Every later point (Gonzalez–Schlegel, GS2).** Taking small steps along
\(-\mathbf g\) (Euler's method) drifts off a curved path: every step leaves
the path along its tangent. GS2 makes each point lie on the path to second
order. From the current point \(\mathbf x_k\), with step length \(s\):

1. The **pivot** is half a step downhill: \(\mathbf x^* = \mathbf x_k +
   \tfrac{s}{2}\,\mathbf u\), with \(\mathbf u = -\hat{\mathbf g}_k\) (or
   \(\pm\mathbf v\) for the first point).
2. The next point is the **energy minimum on the hypersphere**
   \(|\mathbf x - \mathbf x^*| = s/2\) around the pivot.

At that minimum the gradient points through the pivot, so both the gradient
at \(\mathbf x_k\) and the gradient at \(\mathbf x_{k+1}\) are tangent to the
circle arc between them. That arc is GS2's model of the path.

**The minimization on the sphere.** Write the point as \(\mathbf y = \mathbf
x - \mathbf x^*\), and let \(\mathbf p\) be the current trial point, with
gradient \(\mathbf g\) and model Hessian \(\mathbf H\). Minimize the quadratic
model \(\mathbf g^{\mathsf T}(\mathbf y - \mathbf p) + \tfrac12(\mathbf y -
\mathbf p)^{\mathsf T}\mathbf H(\mathbf y - \mathbf p)\) subject to
\(|\mathbf y| = r = s/2\). With a Lagrange multiplier \(\lambda\),
stationarity is

\[
\mathbf g + \mathbf H(\mathbf y - \mathbf p) = \lambda\,\mathbf y
\quad\Longrightarrow\quad
\mathbf y(\lambda) = (\mathbf H - \lambda\mathbf 1)^{-1}(\mathbf H\mathbf p - \mathbf g).
\]

A constrained *minimum* needs \(\mathbf H - \lambda\mathbf 1\) positive
definite, so \(\lambda\) lies below \(\mathbf H\)'s lowest eigenvalue
\(b_0\). In the eigenbasis, with \(c_i\) the components of \(\mathbf H\mathbf
p - \mathbf g\),

\[
|\mathbf y(\lambda)|^2 = \sum_i \frac{c_i^2}{(b_i - \lambda)^2}.
\]

This rises monotonically from 0 (at \(\lambda \to -\infty\)) to infinity (at
\(\lambda \to b_0\)), so \(|\mathbf y| = r\) has exactly one root there, and
bisection finds it. If \(c_0 = 0\) (the "hard case"), \(\lambda = b_0\) and
the missing length goes along the lowest eigenvector. The new point is
evaluated, the Hessian is updated with Bofill's formula, and the solve
repeats. (The curvature along the path turns from negative at the saddle to
positive near the minimum, so BFGS cannot be used here either.) It stops when
the gradient is parallel to \(\mathbf y\): \(|\sin\theta| \le 10^{-3}\). On
HCN this takes two or three gradients per point.

**When to stop.** A direction ends when the largest gradient component falls
below `geomopt_grad_tol`, when the energy rises, or after `irc_max_points`.
It also ends when the path **turns back**. Near the minimum, the lowest point
on the next sphere is the current point itself, which lies on that sphere
too. Planck stops when the new point is within half a radius of the last one:
the minimum is then within one step. The last point is then minimized by the
optimizer that `opt_coords` selects, as in a geometry optimization. The HCN
minimum is linear, where redundant internal coordinates have a singular bend:
the IC optimizer's line search failed there, while Cartesian L-BFGS (the
default) converges in six steps.

**Arc length.** The path is reported as \(E(s)\), with \(s\) the arc length
from the TS: the sum of \(|\mathbf x_{k+1} - \mathbf x_k|\) in mass-weighted
Cartesians, negative backward. It is computed from the geometries, not by
counting steps.

**Worked example: HCN ⇌ HNC, RHF/6-31G\*** (`calculation tsirc`, step 0.1
amu\(^{1/2}\)·Bohr). The TS is the bridged structure of the P-RFO example
above.

| | Planck | PySCF + geomeTRIC 1.1, same step |
|---|---|---|
| \(E_{\text{TS}}\) / Eh | \(-92.7919534188\) | equal |
| forward minimum (HCN) / Eh | \(-92.8751974914\) | within \(3\times10^{-11}\), RMSD \(3\times10^{-6}\) Å |
| backward minimum (HNC) / Eh | \(-92.8553280823\) | within \(1.4\times10^{-9}\), RMSD \(8\times10^{-5}\) Å |
| path length, HCN side / HNC side | 3.20 / 4.29 | 3.25 / 4.32 |
| \(E(s)\) at common arc lengths | — | within \(3.0\times10^{-5}\) Eh |

![The HCN ⇌ HNC reaction path from Planck's tsirc run: the energy relative to the TS against the mass-weighted arc length s, with the HNC minimum, the bridged TS and the HCN minimum drawn above their positions on the path.](irc_hcn_profile.svg)

The profile above is Planck's path. The hydrogen leaves carbon on the right
(HCN, 52.2 kcal/mol below the TS) and nitrogen on the left (HNC, 39.8 kcal/mol
below). At the TS it bridges the C–N bond, and the dashed line marks the long,
partial H–N contact. The curve is not symmetric about \(s = 0\): the HCN side
falls more steeply and ends sooner, because the hydrogen's path to carbon is
shorter in mass-weighted space (2.99 against 3.96 amu\(^{1/2}\)·Bohr in a
straight line). The structures are drawn in one frame: each is aligned onto
the TS and projected onto the TS plane. To regenerate it, run
`tests/inputs/regression/geometry/hcn_hnc_tsirc_631gd.hfinp` with `--json`,
then `scripts/plot_irc_profile.py` on the result.

The straight-line mass-weighted distances from the TS to the two minima are
2.99 and 3.96, so both paths curve a little. Halving Planck's step changes
\(E(s)\) by at most \(2.8\times10^{-6}\) Eh and the path lengths by
\(4\times10^{-4}\): at step 0.1 the path is converged well below its
difference from geomeTRIC. That difference is geomeTRIC's own step error. At
half its step, geomeTRIC moves toward Planck's path: \(E(s)\) within
\(1.2\times10^{-5}\) Eh, path lengths 3.225 and 4.30.

Two traps came up in building this comparison:
- The two programs choose "forward" by different sign conventions, so
  directions are matched by the minimum each one reaches, never by name.
- geomeTRIC returns the IRC as one trajectory, minimum → TS → minimum, so it
  must be split at the TS frame.

\(E(s)\) is not compared point by point. Two programs, or one program at two
step lengths, place their discrete points differently, so the reference is
interpolated at Planck's \(s\) values.

---

## 21. Vibrational Analysis

### Semi-Numerical Hessian

The Hessian matrix is computed by central finite differences of analytic
gradients:

\[
H_{ij} = \frac{\partial^2 E}{\partial X_i \partial X_j}
\approx \frac{\mathbf g_i(\mathbf x + h\hat e_j) - \mathbf g_i(\mathbf x - h\hat e_j)}{2h}
\]

with step size \(h\) (default \(5 \times 10^{-3}\) Bohr, stored in
`_hessian_step`). Done naively this needs \(2 \times 3N\) SCF+gradient
calculations; the next subsections show how Planck needs fewer and runs them
in parallel. The symmetry of the Hessian is enforced by averaging
\((H_{ij} + H_{ji})/2\).

Each displaced point needs exactly what one geometry-optimization step needs:
rebuild the basis and the PCM cavity, run the SCF, run MP2 if requested, and
take the analytic gradient. Planck has one routine for that,
`Opt::run_scf_gradient` (`src/opt/geomopt.cpp`), and both loops call it. The
two used to have separate copies, and only the optimizer's handled MP2: the
Hessian chose its gradient from the SCF type alone, so an MP2 frequency run
would have printed MP2 energies next to HF frequencies. The driver refused
that combination until the copies became one. The lesson is general: when two
loops each "compute the energy and gradient here", a feature added to one is
silently missing from the other.

The one difference is the starting guess. The optimizer warm-starts each SCF
from the previous step's density. The Hessian starts every displaced SCF from
the converged **reference** density, restored before each call, and never from
the previous displacement. Two reasons. The \(+h\) and \(-h\) SCFs must start
from the same density, or the central difference picks up the difference in
where they started. And under MPI (below) each rank sees a different sequence
of displacements, so chaining would make the answer depend on the rank count.

RMP2 and UMP2 frequencies match PySCF to every printed digit, in Cartesian and
spherical bases. The reference takes central differences of PySCF's analytic
MP2 gradient at the same \(h\).

### Where the Cost Goes

The warm start was expected to buy 2–4×. It bought 1.04× on an 18-atom C1
cyclohexane/6-31G (186 → 179 s) and 1.14× on the small regression cases. Two
measurements explain it. A 0.005 Bohr displacement leaves the starting density
about \(10^{-3}\) off, so DIIS still needs about 14 iterations (down from 20) to
reach \(10^{-10}\). And SCF iterations were only 14 % of the run; the analytic
gradients were the rest. **Frequency cost is gradient cost**, so the only
levers that matter remove gradients or run them side by side.

### Symmetry-Unique Displacements

A point-group operation \(R\) maps the molecule onto itself, carrying atom
\(a\) to an image atom \(\sigma(a)\). Write \(\mathbf D_R\) for its \(3N \times
3N\) Cartesian representation: it moves atom \(a\)'s block of three
coordinates to atom \(\sigma(a)\) and rotates it by the \(3\times 3\) matrix
\(\mathbf R\). The energy is invariant, so gradients transform like
displacements,

\[
\mathbf g(\mathbf D_R \mathbf x) = \mathbf D_R\, \mathbf g(\mathbf x),
\qquad\text{hence}\qquad
\mathbf H = \mathbf D_R \mathbf H \mathbf D_R^{T}.
\]

Write \(\mathbf H_{:,a}\) for the three columns of atom \(a\). Displacing atom
\(a\) along \(\boldsymbol\delta\) changes the gradient by \(\mathbf
H_{:,a}\boldsymbol\delta\); its image is a displacement \(\mathbf R
\boldsymbol\delta\) of atom \(b = \sigma(a)\), which changes the gradient by
\(\mathbf D_R \mathbf H_{:,a}\boldsymbol\delta\). So the image atom's columns
need no displacement of their own:

\[
\mathbf H_{:,b} = \mathbf D_R\, \mathbf H_{:,a}\, \mathbf R^{T}.
\]

`compute_hessian` therefore displaces one atom per symmetry orbit and fills
the rest after the loop. `Symmetry::cartesian_symmetry_operations`
(`src/symmetry/vibrational_symmetry.cpp`) builds \(\mathbf D_R\) for every
operation of the **full** group from libmsym, on `_standard`, the frame the
Hessian displaces (mode labels use only an Abelian subgroup; the Hessian needs
the full group, because CH\(_4\)'s four hydrogens are related only by \(C_3\)
and \(S_4\)). It returns nothing when symmetry is off, the group is C\(_1\) or
linear, or an operation fails to map the geometry, and then every atom is
displaced. CH\(_4\) (T\(_d\)) needs 12 gradients instead of 30, NH\(_3\)
(C\(_{3v}\)) 12 instead of 24, water 12 instead of 18; a C\(_1\) molecule
gains nothing. CH\(_4\)'s frequencies equal the `use_symm .false.` run, which
displaces every atom, to every printed digit.

A further saving is left on the table: within a unique atom, the directions
its own site symmetry relates are still all displaced (the oxygen of water
sits on the \(C_2\) axis). The code marks it with a `ponytail:` comment.

### Displacements Across MPI Ranks

The displaced gradients share nothing, so they are split round-robin across
MPI ranks. The interesting part is that each gradient is *itself*
MPI-distributed: the direct Fock build, the DFT grid and the conventional ERI
build all stripe their work over ranks. Inside `Mpi::ScopedLocal` the compute
layer's communicator `Mpi::comm()` (`src/base/mpi_env.h`) is
`MPI_COMM_SELF`, so those stripes see one rank and each rank runs whole
gradients with the serial code path. One world allreduce of the \(9N^2\)
Hessian then assembles the columns, and the symmetry images are filled
after it. Every kernel reaches MPI only through `mpi_env.h`, which is what
makes this switch one line.

One rule follows from how MPI fails. A displacement that errors must not
return before that allreduce, or the other ranks wait in it forever (a missing
collective shows up as a hang, not an error). The failure is carried to the
reduce as a flag instead. The result is bitwise equal to the serial run at 2,
3 and 4 ranks; dropping the allreduce makes the gate fail, which was checked by
deleting it.

### Toward an Analytic Hessian

The semi-numerical Hessian costs \(6U\) gradients for \(U\) symmetry-unique atoms, each a warm-started SCF of about 14 Fock builds plus a gradient pass: roughly \(84U\) Fock builds. An analytic SCF Hessian (Pople, Krishnan, Schlegel and Binkley, 1979 — implemented in Planck for RHF, UHF, ROHF, RKS, and UKS, plus RHF with RI-JK; illustrated below for RHF) replaces that with two parts:

- **Explicit** (orbitals held fixed), the gradient differentiated once more with \(\mathbf P\) and \(\mathbf W\) frozen:
\[
\sum_{\mu\nu} P_{\mu\nu} h^{xy}_{\mu\nu} + \tfrac14\sum_{pqrs}\Gamma_{pqrs}\,(pq|rs)^{xy} - \sum_{\mu\nu} W_{\mu\nu} S^{xy}_{\mu\nu} + V_{nn}^{xy}.
\]
- **Response**: the orbital response \(\mathbf U^{x}\) to each coordinate from the CPHF equations \(\mathbf A\mathbf U^{x} = -(\mathbf F^{x} - \boldsymbol\varepsilon\mathbf S^{x})_{vo}\), with \(U^x_{ij} = -\tfrac12 S^x_{ij}\) fixed by orthonormality.

The response needs \(3U\) solves of about 10–15 operator applications each. One Fock build per application makes that 30–45\(U\) Fock builds: at best a 2× win, which MPI across displacements already matches. If all right-hand sides share one integral pass per iteration (the block response solve of Section 25), the whole Hessian costs about 15 Fock builds plus a few gradient passes, regardless of the number of atoms. So the shared pass is what decides whether an analytic Hessian is worth having, and it was built and measured first.

**Second derivatives by the shift rule, twice.** Differentiating a Cartesian Gaussian raises or lowers one index, \(D_q\phi_{\mathbf e} = 2\zeta\phi_{\mathbf e+1_q} - e_q\phi_{\mathbf e-1_q}\). Applying it twice to one centre gives

\[
D_pD_q\phi_{\mathbf e} = 4\zeta^2\phi_{\mathbf e+1_p+1_q} - 2\zeta(e_p+\delta_{pq})\phi_{\mathbf e+1_q-1_p} - 2\zeta e_q\phi_{\mathbf e+1_p-1_q} + e_q(e_p-\delta_{pq})\phi_{\mathbf e-1_p-1_q},
\]

and on two different centres the product of two first-derivative rules. Every derivative integral is then a combination of ordinary integrals at shifted angular momentum.

**Translational invariance does most of the work.** Moving every centre together changes nothing, so derivatives with respect to one centre follow from the others:

| Integral | What is computed | What follows |
|---|---|---|
| \(S\), \(T\) (depend on \(\mathbf A-\mathbf B\)) | the bra–bra block AA | AB \(= -\)AA, BB \(=\) AA |
| \(V\) for one nucleus at \(\mathbf C\) | AA, AB, BB | \(\partial_C = -(\partial_A+\partial_B)\): CC \(=\) AA \(+\) AB \(+\) AB\(^T\) \(+\) BB, AC \(= -\)(AA \(+\) AB) |
| \((AB|CD)\) | the \(9\times 9\) block over A, B, C | \(\partial_D = -(\partial_A+\partial_B+\partial_C)\) |

No operator-centre or fourth-centre kernel is needed. The 1e functions are `_compute_1e_deriv2_AA`, `_compute_nuclear_deriv2`, `_compute_1e_first_derivatives` and `_compute_1e_hessian`; the ERI ones `_compute_eri_deriv2_elem` and `_compute_eri_hessian` (all `src/integrals/os.cpp`).

**The block kernel.** Evaluated component by component, the ERI second derivatives cost 5.68 s on H\(_2\)O\(_2\)/6-31G\*, over 100× the gradient's first-derivative pass. The gradient's own block kernel shows the fix. It runs one recurrence per primitive quartet and contracts it with weights \(1, 2\alpha, 2\beta, 2\gamma\). Every second-derivative term is a monomial of degree at most 2 in the exponents, so `HgpDeriv2BlockKernel` (`src/integrals/hgp_deriv2_block_eri.h`) needs:

- one recurrence to \((L_{AB}+2 \,|\, L_{CD}+2)\);
- ten contractions (\(1, \alpha, \beta, \gamma\) and their degree-2 products);
- 21 horizontal transfers to the shifted shell quartets.

It matches the per-component kernel to \(6\times10^{-15}\) and runs in 0.115 s, below one whole gradient run on the same molecule.

**How it is checked, and a lesson about checks.** Each piece is compared with five-point finite differences of something computed independently: \(\mathbf S^{x}\) and \(\mathbf h^{x}\) against differences of \(\mathbf S\) and \(\mathbf T+\mathbf V\), and each explicit Hessian against differences of the matching gradient term at fixed densities (`planck-hessian-terms`, C\(_1\) H\(_2\)O\(_2\), agreement to \(10^{-11}\) relative). Symmetry and translational invariance are checked too. To see what each check can catch, the code was broken on purpose. Giving one cross-centre shift the wrong exponent left the ERI Hessian perfectly symmetric and translationally invariant: both structural checks still passed. Only the finite-difference comparison failed (relative error 13). Structural checks are necessary but cheap to satisfy; a value check against an independent reference is what proves a derivative.

**Derivative Fock matrices.** The CPHF right-hand sides need \(\mathbf G^{x}[\mathbf P] = \mathbf J^{x} - \tfrac12\mathbf K^{x}\), the Fock build differentiated with the density held fixed, for all \(3N\) coordinates. A derivative integral \((ij|kl)^{x}\) has the same 8-fold index symmetry as \((ij|kl)\) itself, so the batched Fock build's idea applies unchanged: each unique quartet's 12 derivatives (four centres, three directions) go through the same orbit accumulator, each into the output of its own coordinate. `_compute_derivative_fock` does this in one pass on the gradient's derivative block kernels: 0.032 s for all 12 matrices of H\(_2\)O\(_2\)/6-31G\*, equal to finite differences of the Fock build to \(4\times10^{-12}\) relative.

**The response and the assembly.** The coupled-perturbed equations for all \(3N\) coordinates are one block solve on the SCF's own orbital Hessian (`solve_nuclear_response`, `src/freq/analytic_hessian.cpp`):

\[
(\varepsilon_a-\varepsilon_i)\,U^x_{ai} + [\mathbf G(\delta\mathbf P_U)]_{ai} = -(F^x_{ai} - \varepsilon_i S^x_{ai}) + 2\,[\mathbf C_v^{T}\mathbf G(\mathbf C_o\mathbf S^x_{oo}\mathbf C_o^{T})\mathbf C_o]_{ai}.
\]

The left side is the same operator the polarizability uses. The last term looks odd until you remember that the occupied–occupied block of the response is not solved for: orthonormality fixes it at \(U^x_{ij} = -\tfrac12 S^x_{ij}\), and its own response density moves to the right-hand side. PySCF writes the equations with that block inside the first-order orbitals; moving it out gives exactly this term, which is how the two conventions were reconciled. `analytic_rhf_hessian` then adds the response to the explicit terms and the nuclear repulsion Hessian, contracting it as PySCF's `hess_elec` does.

There is no cheap independent check of \(\mathbf U^{x}\) itself; the assembled Hessian is its test. Against PySCF's `hessian.RHF` every element agrees to \(\le 8\times10^{-10}\) Ha/Bohr\(^2\) on water and C\(_1\) H\(_2\)O\(_2\)/6-31G\*. The semi-numerical Hessian is \(10^{-5}\) off on the same molecules: that is its finite-difference step error, which the analytic Hessian does not have. A second, free check comes from the assembly: the response terms are not symmetric one by one, but their sum must be, and before symmetrizing the matrix is symmetric to \(10^{-10}\).

`hessian auto` (the default in `%begin_geom`) automatically selects the analytic
Hessian wherever supported (RHF, UHF, ROHF, RKS, and UKS with LDA/GGA/hybrids/RSH
on `fine`/`ultrafine` default grids, plus RHF with RI-JK) and falls back to
semi-numerical otherwise; `hessian analytic` requires it and `hessian numerical`
forces finite differences. It is 12× faster on water, 4.3× on H\(_2\)O\(_2\) and 6.9× on an 18-atom C\(_1\) cyclohexane (143.8 → 20.8 s, all 48 frequencies within 0.06 cm\(^{-1}\)). It solves the response only for one atom per symmetry orbit and fills the other columns from the point-group operations, exactly as the semi-numerical Hessian does with its displacements. Under MPI its integral passes split over ranks, and at equal ranks it still wins by 6.3× on cyclohexane. It works in Cartesian and spherical basis sets and with ECPs (`docs/ANALYTIC_HESSIAN.md`, `src/freq/analytic_hessian.cpp`, `src/dft/analytic_hessian.cpp`). For RHF, the same first-order responses also give the IR and Raman intensities without any displacement: the dipole derivatives from \(\mathbf U^{x}\), and the polarizability derivatives by Wigner's \(2n+1\) rule from \(\mathbf U^{x}\) and the three field responses, with no second-order solve (`docs/ANALYTIC_PROPERTY_DERIVATIVES.md`).

### Mass-Weighting and Eckart Projection

The mass-weighted Hessian is:

\[
\tilde H_{ij} = \frac{H_{ij}}{\sqrt{m_i m_j}}
\]

where \(m_i\) is the mass of the atom to which Cartesian coordinate \(i\)
belongs.

Six vibrational modes correspond to rigid-body translation and rotation and
have zero frequency. These are projected out using the **Eckart conditions**:
six orthonormal vectors in \(\mathbb{R}^{3N}\) are constructed that span the
translational and rotational subspace, and the \(3N \times 3N\) projector onto
the vibrational subspace is applied to \(\tilde{\mathbf H}\) before diagonalization:

\[
\tilde{\mathbf H}^{vib} = \mathbf P \tilde{\mathbf H} \mathbf P,\quad
\mathbf P = \mathbf I - \sum_{k=1}^{6} \mathbf d_k \mathbf d_k^T
\]

### Normal Mode Frequencies

The \(3N - 6\) non-zero eigenvalues \(\lambda_k\) of \(\tilde{\mathbf H}^{vib}\)
give vibrational frequencies:

\[
\tilde\nu_k = \frac{1}{2\pi c}\sqrt{\lambda_k}
\]

converted to cm\(^{-1}\) by multiplying by appropriate unit factors. Imaginary
frequencies (negative \(\lambda_k\)) correspond to transition states or saddle
points on the potential energy surface.

The zero-point energy is:

\[
E_{ZPE} = \frac{1}{2}\sum_{k=1}^{3N-6} h\nu_k
\]

Vibrational symmetry labels are assigned in `src/symmetry/vibrational_symmetry.cpp`
by applying each operation's \(\mathbf D_R\) to a normal mode and matching the
resulting characters against the irreps of the largest Abelian subgroup.

### IR Intensities and Raman Activities

A frequency says where a band is; an intensity says how strong it is. In the
**double-harmonic** approximation (harmonic potential, property linear in the
displacement) both intensities come from the derivative of a molecular
property along a normal mode: the dipole \(\boldsymbol\mu\) for infrared
absorption, the polarizability \(\boldsymbol\alpha\) for Raman scattering.

**One loop, one more output per displacement.** The semi-numerical Hessian
already runs an SCF at every \(\pm h\) displacement. That SCF also gives the
dipole for nothing, and \(\boldsymbol\alpha\) for three CPHF/CPKS solves
(Section 25). So the displacement runner returns a pair, the gradient and a
**property vector** \(\mathbf p\) (\(\boldsymbol\mu\), then
\(\alpha_{xx},\alpha_{xy},\alpha_{xz},\alpha_{yy},\alpha_{yz},\alpha_{zz}\)
with `raman .true.`), and the loop central-differences \(\mathbf p\) exactly as
it does the gradient:

\[
\frac{\partial \mathbf p}{\partial x_j} \approx
\frac{\mathbf p(\mathbf x + h\hat{\mathbf e}_j) - \mathbf p(\mathbf x - h\hat{\mathbf e}_j)}{2h}.
\]

The dipole rows of that matrix are the **atomic polar tensors**. The property
columns ride the same MPI allreduce as the Hessian. A rank that ran no
displacement does not know how long \(\mathbf p\) is, so the reduce also carries
that length.

**The symmetry fill generalizes, with one change.** The image atom's Hessian
columns came from \(\mathbf H_{:,b} = \mathbf D_R \mathbf H_{:,a}\mathbf
R^{T}\), because the gradient transforms like a displacement. A property
transforms in its own way, \(\mathbf p(\mathbf D_R\mathbf x) = \mathbf T_R\,
\mathbf p(\mathbf x)\), with \(\mathbf T_R = \mathbf R\) for the dipole and
\(\boldsymbol\alpha \to \mathbf R\boldsymbol\alpha\mathbf R^{T}\) for the
polarizability (a \(6\times 6\) map on the packed components). Differentiating
gives the same relation with \(\mathbf D_R\) replaced by \(\mathbf T_R\):

\[
\frac{\partial \mathbf p}{\partial \mathbf x_b} =
\mathbf T_R\,\frac{\partial \mathbf p}{\partial \mathbf x_a}\,\mathbf R^{T}.
\]

**From Cartesian to normal coordinates.** Let \(\mathbf L\) hold the orthonormal
eigenvectors of the mass-weighted Hessian, so that \(\mathbf x = \mathbf
M^{-1/2}\mathbf L\mathbf Q\). Then

\[
\frac{\partial \mathbf p}{\partial Q_k} = \sum_j \frac{\partial \mathbf p}{\partial x_j}\,\frac{L_{jk}}{\sqrt{m_j}}.
\]

This is why `vibrational_analysis` now keeps the mass-weighted eigenvectors:
the printed normal modes are un-mass-weighted and renormalized, which throws
away exactly the scaling this sum needs.

**IR intensity.** The integrated absorption coefficient of a fundamental is

\[
A_k = \frac{N_A}{12\,\varepsilon_0 c^2}\left|\frac{\partial\boldsymbol\mu}{\partial Q_k}\right|^2 .
\]

With \(\partial\mu/\partial Q\) in \(e/\text{amu}^{1/2}\), the prefactor is
\(N_A e^2/(12\varepsilon_0 c^2\,\text{amu}) = 974.88\) km/mol, computed in the
code from CODATA constants rather than typed in. It is the familiar 42.2561
km/mol per \((\text{D}/\text{Å})^2/\text{amu}\) after \(1\ e\,a_0/a_0 =
4.8032\) D/Å.

**Raman activity.** For a randomly oriented molecule only two rotational
invariants of \(\boldsymbol\alpha' = \partial\boldsymbol\alpha/\partial Q_k\)
survive: the mean \(a' = \operatorname{tr}\boldsymbol\alpha'/3\) and the
anisotropy

\[
\gamma'^2 = \tfrac12\left[(\alpha'_{xx}-\alpha'_{yy})^2 + (\alpha'_{yy}-\alpha'_{zz})^2
+ (\alpha'_{zz}-\alpha'_{xx})^2 + 6(\alpha'^2_{xy}+\alpha'^2_{xz}+\alpha'^2_{yz})\right].
\]

Planck prints the **activity** \(S_k = 45a'^2 + 7\gamma'^2\) in Å\(^4\)/amu and
the **depolarization ratio** \(\rho_k = 3\gamma'^2/(45a'^2+4\gamma'^2)\). A
totally symmetric mode can have \(\rho\) anywhere in \([0, 0.75)\), and every
other mode has \(\rho = 0.75\) exactly. That is a free check: CH\(_4\)'s
symmetric stretch prints \(\rho = 0\) and its T\(_2\) and E modes 0.75.

**Checking it.** PySCF has no IR or Raman module, so the reference is the
same double-harmonic analysis built from PySCF quantities at the same
displaced geometries: PySCF's analytic gradient, its dipole and
`pyscf-properties`' polarizability, with Planck's masses, basis files and
Bohr (`tests/pyscf/vibrational_spectrum_references.py`). On water (RHF,
B3LYP), the water cation (UHF, spherical UKS PBE) and CH\(_4\), every IR
intensity agrees to \(\le 5\times10^{-5}\) km/mol and every Raman activity to
\(\le 1.4\times10^{-5}\) Å\(^4\)/amu.

**A lesson the CH\(_4\) gate taught.** The first version of the
\(6\times 6\) map wrote the \(\boldsymbol\alpha\) block into the *dipole's*
columns of \(\mathbf T_R\) (an index offset of 3). Water, with symmetry off,
never uses the fill and passed. CH\(_4\) with symmetry on had correct IR
intensities, because the dipole block was untouched, but unequal activities
for its triply degenerate modes and \(\rho = 0.10\) for the symmetric stretch.
The same molecule with symmetry off was right, which located the bug in the
fill. A symmetry-off fixture cannot test symmetry code; keep a symmetric one.

What is not covered: IR for correlated gradients (MP2, double hybrids). Their
dipole is the relaxed correlated one, not the SCF dipole, so those frequency
runs print no intensities and say why. Raman is refused wherever the
polarizability is (PCM, double hybrids) and for correlated methods. ROHF Raman
*is* supported semi-numerically via the ROHF response polarizability (only the
analytic-Hessian Raman path is RHF-only, so `hessian auto` falls back to
semi-numerical for ROHF/UHF/KS Raman).
With `laser_wavelength` the activities use \(\boldsymbol\alpha(\omega)\) at the
laser frequency (Section 25) and Planck also prints the Stokes cross-section
at 298.15 K,

\[
\frac{d\sigma_k}{d\Omega} = \frac{(2\pi)^4}{45}\,(\tilde\nu_0-\tilde\nu_k)^4\,
\frac{h}{8\pi^2 c\,\tilde\nu_k}\,\frac{S_k}{1 - e^{-hc\tilde\nu_k/k_BT}},
\]

in cgs units with \(S_k\) in cm\(^4\)/g (Polavarapu, *J. Phys. Chem.* **94**,
8106 (1990)). The \((\tilde\nu_0-\tilde\nu_k)^4\) factor is why a shorter
laser wavelength scatters so much more strongly.

---

## 22. Kohn-Sham Density Functional Theory

Most of this chapter is general KS-DFT theory. The explicit grid presets,
supported-functional notes, and code maps are Planck-specific documentation.

### The Kohn-Sham Equations

Kohn-Sham DFT maps the interacting many-electron problem onto a fictitious system of non-interacting electrons moving in an effective potential \(v_s(\mathbf r)\) that yields the same ground-state density as the real system. The total electronic energy is:

\[
E[P] = T_s[P] + V_{ne}[P] + J[P] + E_{xc}[P] + V_{nn}
\]

where \(T_s\) is the non-interacting kinetic energy, \(V_{ne}\) is the electron-nuclear attraction, \(J\) is the Coulomb (Hartree) energy, \(E_{xc}\) is the exchange-correlation energy, and \(V_{nn}\) is the nuclear repulsion. Minimising \(E[P]\) under the constraint that the KS orbitals are orthonormal leads to the KS secular equations:

\[
F^{KS}_{\mu\nu} = h_{\mu\nu} + J_{\mu\nu} + V^{xc}_{\mu\nu}
\]

This is identical in structure to the HF Fock matrix, with the HF exchange matrix \(K\) replaced by the XC potential matrix \(V^{xc}\). In a Gaussian-basis implementation the KS and HF SCF loops therefore look very similar: the main structural difference is how the two-electron contribution to the Fock matrix is assembled (Coulomb only, no exchange, plus \(V^{xc}\) from numerical integration).

For semilocal functionals this statement is literal. For hybrids one adds
exact exchange back explicitly. Global hybrids use a scaled full-range exchange
matrix. Range-separated hybrids and range-separated double hybrids split the
exchange into full-range and short-range pieces, so the KS build forms
\(\alpha K^{\text{full}} + \beta K^{\text{SR}}(\omega)\), with coefficients
set by the chosen functional. Double hybrids then add a post-KS MP2-like
correction scaled by the functional's perturbative coefficient.

### Exchange-Correlation Functional Families

#### LDA (Local Density Approximation)

The XC energy depends only on the local electron density \(\rho(\mathbf r)\):

\[
E_{xc}^{LDA}[\rho] = \int \rho(\mathbf r)\, \varepsilon_{xc}^{LDA}(\rho(\mathbf r))\, d\mathbf r
\]

Common LDA components include:
- **Slater exchange** (`lda_x` in libxc): the Dirac expression \(\varepsilon_x = -\tfrac{3}{4}\left(\tfrac{3}{\pi}\right)^{1/3}\rho^{1/3}\)
- **VWN5 correlation** (`lda_c_vwn` in libxc — note libxc names VWN5 plain `lda_c_vwn` without a `_5` suffix): Vosko-Wilk-Nusair parametrisation of the uniform electron gas correlation energy (the most common LDA correlation functional)

The combination Slater + VWN5 is referred to as SVWN.

#### GGA (Generalized Gradient Approximation)

The XC energy also depends on the density gradient:

\[
E_{xc}^{GGA}[\rho] = \int f(\rho(\mathbf r),\, |\nabla\rho(\mathbf r)|^2)\, d\mathbf r
\]

GGA functionals satisfy more exact constraints than LDA and generally give better geometries and energies. Common exchange-correlation pairings include:

| Exchange | Correlation | Combination name |
|---|---|---|
| B88 (`gga_x_b88`) | LYP (`gga_c_lyp`) | BLYP |
| B88 | P86 (`gga_c_p86`) | BP86 |
| B88 | PW91 (`gga_c_pw91`) | BPW91 |
| PW91 (`gga_x_pw91`) | PW91 | PW91 |
| PBE (`gga_x_pbe`) | PBE (`gga_c_pbe`) | PBE (default) |

#### Meta-GGA (kinetic-energy density)

The next rung adds the kinetic-energy density of the occupied orbitals, per
spin, in libxc's convention:

\[
\tau_\sigma(\mathbf r) = \tfrac12 \sum_{i\in\sigma} |\nabla\psi_i(\mathbf r)|^2
= \tfrac12 \sum_{\mu\nu} P^\sigma_{\mu\nu}\, \nabla\phi_\mu(\mathbf r) \cdot \nabla\phi_\nu(\mathbf r),
\qquad
E_{xc}^{mGGA} = \int f(\rho, \sigma, \tau)\, d\mathbf r .
\]

τ tells the functional what kind of region it is in. In a one-orbital
region (a bond to hydrogen, a lone pair) τ equals the von Weizsäcker value
\(|\nabla\rho|^2/8\rho\); in a slowly varying region it approaches the
uniform-gas value. Functionals such as SCAN and r2SCAN use the ratio to
switch between the two limits, which removes much of a GGA's
self-interaction error at semilocal cost. Common ones: r2SCAN, TPSS, M06-L
(pure); M06-2X, r2SCAN0, TPSSh (global hybrids); M11 (range-separated).

The second form of τ above is the point to notice: τ is a contraction of
the density matrix, like ρ and ∇ρ, and it needs only the AO gradients a GGA
already evaluates. The KS matrix gains one term,

\[
V^{\tau}_{\mu\nu} = \sum_g w_g\, v_{\tau,g}\, \tfrac12\, \nabla\phi_\mu(\mathbf r_g) \cdot \nabla\phi_\nu(\mathbf r_g),
\qquad v_\tau = \partial f/\partial\tau .
\]

Three consequences follow, and each is a place a meta-GGA differs from a GGA
in practice:

- **No CPHF in the gradient.** Because τ is a functional of \(P\), the KS
  energy stays variational in \(P\), and the gradient needs only
  \(\partial\tau/\partial R\). That derivative moves the AO gradients, so it
  uses the AO second derivatives the GGA gradient already computes.
- **The response kernel grows.** TDDFT, stability, SOSCF and the
  polarizability need libxc's mixed second derivatives
  \(v2rhotau\), \(v2sigmatau\), \(v2tau2\), which add a δv_τ to the trial
  potential and a matching \(V^\tau\)-shaped projection.
- **Grids matter more.** τ and \(v_\tau\) vary sharply near nuclei and in
  bonds, so meta-GGA energies converge more slowly with the grid than GGA
  ones. Planck's default grid gives energies equal to PySCF on the same
  grid, but its gradients failed the orientation audit (benzene M06-L
  \(4.9\times10^{-5}\) Ha/Bohr against a \(3\times10^{-5}\) tier), so
  meta-GGA gradients, geometry optimization and frequencies run only on
  `grid ultrafine`. A τ-aware pruning rule ("V5") is the open fix.

Input needs nothing new: a libxc name such as `mgga_x_r2scan` /
`mgga_c_r2scan`, or a combined `hyb_mgga_xc_*` entry, resolves through the
custom-functional path. Laplacian-dependent meta-GGAs (BR89, TB09) are
refused by name. Full record: `docs/META_GGA_SCOPE.md`.

#### Hybrids, range separation, and double hybrids

Global hybrids mix a fraction of Hartree-Fock exchange into the KS reference:

\[
E_{xc}^{hyb} = a_x E_x^{HF} + (1-a_x)E_x^{DFT} + E_c^{DFT}
\]

Range-separated hybrids split the Coulomb operator into long-range and
short-range pieces,

\[
\frac{1}{r_{12}} = \frac{\operatorname{erf}(\omega r_{12})}{r_{12}}
                 + \frac{\operatorname{erfc}(\omega r_{12})}{r_{12}},
\]

and then apply different exact-exchange fractions to the two pieces. In
A convenient parameterization of the exact-exchange contribution is

\[
K^{xc}_{exact} = \alpha K^{full} + \beta K^{SR}(\omega).
\]

That form covers screened hybrids such as HSE06 (\(\alpha=0\),
\(\beta=0.25\), \(\omega \approx 0.11\)) and range-separated double hybrids
such as \(\omega\)B2PLYP.

Double hybrids extend the hybrid idea once more:

\[
E^{DH} = E^{KS-hyb} + c_{PT2} E^{(2)}.
\]

In a double hybrid, the converged KS orbitals and orbital energies are passed
to the restricted/unrestricted MP2 correlation kernel; no additional HF SCF
is performed. Only the correlation energy is scaled. For B2PLYP,
\(a_x = 0.53\) and \(c_{PT2} = 0.27\), while the semilocal SCF mixture is
\(0.47E_x^{B88}+0.73E_c^{LYP}\). The restricted analytic derivative, including
KS orbital relaxation and moving-grid XC response, is developed in
[Section 15](#double-hybrid-analytic-gradients).

### Numerical Integration: Molecular Grid

Because \(V^{xc}_{\mu\nu}\) has no analytic closed form, it is evaluated numerically:

\[
V^{xc}_{\mu\nu} = \int \phi_\mu(\mathbf r)\, v_{xc}(\mathbf r)\, \phi_\nu(\mathbf r)\, d\mathbf r
\approx \sum_g w_g\, \phi_\mu(\mathbf r_g)\, v_{xc}(\mathbf r_g)\, \phi_\nu(\mathbf r_g)
\]

The sum runs over quadrature grid points \(\{\mathbf r_g, w_g\}\). A standard
molecular grid is built from three layers:

#### Radial grid — Treutler-Ahlrichs M4

Each atom's radial shells are placed according to the Treutler-Ahlrichs M4 mapping, which concentrates points near the nucleus (where \(\rho\) varies rapidly) and uses element-specific radii. The number of radial shells is an increasing function of both the grid quality preset and the row of the periodic table.

#### Angular grid — Lebedev quadrature

At each radial shell, angular integration is performed using a Lebedev grid of order \(N_\Omega\). Lebedev grids integrate polynomials in \((x, y, z)\) exactly up to a maximum degree that grows with \(N_\Omega\). Many practical grids use five angular shell sizes arranged in five radial regions (pruning).

#### Five-region pruning

To reduce cost without sacrificing accuracy, the molecular grid is pruned: regions far from and very close to the nucleus use coarser angular grids, while the valence shell region uses the finest grid.

#### Becke partitioning

A single-centre quadrature cannot integrate the full molecular density accurately. The Becke scheme partitions space into atom-centred cells using smooth step functions \(s_{ij}(\mathbf r)\) derived from a confocal elliptic coordinate:

\[
\mu_{ij} = \frac{|\mathbf r - \mathbf R_i| - |\mathbf r - \mathbf R_j|}{|\mathbf R_i - \mathbf R_j|}
\]

Three applications of the Hermite switch \(f_k(\mu) = \tfrac{3}{2}\mu - \tfrac{1}{2}\mu^3\) smooth the partition. A common refinement is Treutler-Becke size-adjusted partitioning, which accounts for the different atomic radii of unlike atom pairs. The effective grid weight at point \(\mathbf r\) on atom \(i\) is:

\[
w_i(\mathbf r) = \frac{P_i(\mathbf r)}{\sum_k P_k(\mathbf r)} \cdot w_i^{radial-angular}
\]

#### Grid quality presets

Planck's production default is `grid fine` with `grid_policy pyscf-nwchem-2.13`
(`GridPruningPolicy::PySCFNWChem213` in `src/base/types.h` and
`src/dft/base/grid.h`), which maps `Coarse`/`Normal`/`Fine`/`UltraFine` to
PySCF 2.13's `nwchem_prune` levels 1/3/5/7. When `grid_policy legacy`
(`LegacyOrcaIndexV1`) is selected, the five-region angular schedules
(`angular_shells_for_scheme` in `src/dft/base/grid.h`) are:

| Preset | Angular scheme | Pruned regions (5, legacy policy) |
|---|---|---|
| `Coarse` | 3 | 26 / 50 / 110 / 194 / 110 |
| `Normal` | 4 | 26 / 110 / 194 / 302 / 194 |
| `Fine` | 5 | 26 / 194 / 302 / 434 / 302 |
| `UltraFine` | 6 | 50 / 302 / 434 / 590 / 434 |

(H and He decrement the scheme by 1 when `reduce_light_atoms` is active, e.g.
scheme 3 → scheme 2: `14 / 26 / 50 / 110 / 50`.)

The practical lesson from cross-code benchmarking is that the choice of grid
matters as much as the SCF convergence threshold. Different programs often use
different radial maps, pruning schemes, and angular shell families, so
cross-code comparisons should align grid quality carefully before interpreting
small energy differences as functional or implementation errors.

### AO Evaluation on the Grid

The AO values and gradients at every grid point are typically stored in arrays
of shape `(N_grid, N_AO)`. These are computed once before the KS iteration
begins. For each grid point and each AO
\(\phi_\mu\), the value and Cartesian gradient components are evaluated from the
contracted shell data in the `Basis` object.

### Density and XC Evaluation

Given the density matrix \(P_{\mu\nu}\), the electron density at grid point \(g\) is:

\[
\rho(\mathbf r_g) = \sum_{\mu\nu} P_{\mu\nu}\, \phi_\mu(\mathbf r_g)\, \phi_\nu(\mathbf r_g)
\]

For GGA functionals, the gradient \(\nabla\rho\) and the reduced gradient invariant \(\sigma = |\nabla\rho|^2\) are also needed.

An XC library such as libxc is then called with the density (and gradient for GGA) arrays to return the XC energy density \(\varepsilon_{xc}(\rho)\) and the potential derivatives \(v_\rho = \partial(\rho\varepsilon_{xc})/\partial\rho\) and \(v_\sigma = \partial(\rho\varepsilon_{xc})/\partial\sigma\). The XC energy is:

\[
E_{xc} = \sum_g w_g\, \rho(\mathbf r_g)\, \varepsilon_{xc}(\mathbf r_g)
\]

### XC Matrix Assembly

The XC potential matrix element is:

\[
V^{xc}_{\mu\nu} = \sum_g w_g\, v_{\rho,g}\, \phi_\mu(\mathbf r_g)\, \phi_\nu(\mathbf r_g)
+ 2\sum_g w_g\, \mathbf v_{\sigma,g} \cdot \nabla\rho_g \cdot \left[\phi_\mu \nabla\phi_\nu + \phi_\nu \nabla\phi_\mu\right]_g
\]

The second term (present only for GGA) involves the density gradient and the AO gradients on the grid.

### KS-DFT SCF Loop

The KS SCF loop follows the same outer structure as the HF loop:

1. Compute 1e integrals (\(S\), \(T\), \(V_{ne}\)), build orthogonalizer, form initial guess
2. At each iteration:
   a. Build the Coulomb matrix \(J[P]\) using the standard ERI or direct path
   b. Evaluate the density \(\rho\) and gradient \(\nabla\rho\) on the molecular grid
   c. Call libxc to get \(\varepsilon_{xc}\), \(v_\rho\), \(v_\sigma\) on the grid
   d. Assemble \(V^{xc}_{\mu\nu}\) by numerical quadrature
   e. Form the KS Fock matrix \(F^{KS} = h + J + V^{xc}\)
   f. Solve the KS secular equation, update \(P\), check convergence

For RKS the alpha and beta XC contributions are identical; for UKS they differ because \(\rho_\alpha \neq \rho_\beta\).

Step 2f can optionally be replaced by a second-order Newton step in orbital
rotation space (§7, SOSCF), for LDA, GGA, meta-GGA, global-hybrid, and
range-separated-hybrid, and VV10 functionals. The main DFT-specific piece is the
orbital Hessian's XC contribution: instead of a stored ERI transform, it is
an analytic contraction of libxc's second-derivative kernel \(f_{xc}\)
against the trial response density on the grid via a precomputed XC
second-derivative kernel (`prepare_{rks,uks}_xc_kernel` and `kernel->apply`
in `src/dft/analytic_hessian.cpp`, composed in `src/dft/ks_orbital_hessian.cpp`);
hybrids add a direct exchange response on
the same trial density. PCM and symmetry blocking fall back to DIIS with a
warning. See §7's "DFT: the Hessian Has No Single
Matrix".

### DFT Code Map

| Task | File | Function/struct |
|---|---|---|
| Treutler-Ahlrichs radial grid | `src/dft/base/radial.h` | `MakeTreutlerAhlrichsGrid` |
| Lebedev angular grid | `src/base/angular.h` | `MakeLebedevGrid` |
| Atomic and molecular grid | `src/dft/base/grid.h` | `MakeAtomicGrid`, `MakeMolecularGrid` |
| Becke partitioning | `src/dft/base/grid.h` | `becke_partition_weight` |
| libxc functional wrapper | `src/dft/base/wrapper.h` | `DFT::XC::Functional` |
| AO evaluation on grid | `src/dft/ao_grid.h` | `AOGridEvaluation` |
| Density on grid | `src/dft/xc_grid.cpp` | `evaluate_density_on_grid` |
| XC energy and potential on grid | `src/dft/xc_grid.cpp` | `evaluate_xc_on_grid` |
| XC matrix \(V^{xc}_{\mu\nu}\) | `src/dft/ks_matrix.cpp` | `assemble_xc_matrix` |
| Full KS potential | `src/dft/ks_matrix.cpp` | `combine_ks_potential` |
| KS-DFT main loop | `src/dft/ks_scf.cpp` | `DFT::run_ks_scf` |
| Analytic XC Hessian-vector product (`fxc`, for SOSCF) | `src/dft/analytic_hessian.cpp`, `src/dft/ks_orbital_hessian.cpp` | `prepare_{rks,uks}_xc_kernel`, `RKSXCKernel::apply`, `UKSXCKernel::apply`, `orbital_energy_difference_diagonal` |
| libxc `fxc` wrapper | `src/dft/base/wrapper.h` | `evaluate_{lda,gga,mgga}_fxc` |
| D3 and D4 dispersion energy and gradient | `src/dft/dispersion.cpp` | `DFT::Dispersion::compute` (the `d4` branch calls dftd4), `parameter_set_name` |
| Meta-GGA τ on the grid | `src/dft/xc_grid.cpp` | `evaluate_density_channel` (only when `needs_tau`) |
| Meta-GGA \(V^\tau\) | `src/dft/ks_matrix.cpp` | `assemble_xc_matrix` |
| Meta-GGA gradient grid gate | `src/dft/capabilities.cpp` | `validate_qualified_meta_gga_grid` |
| Main and VV10 grids for a geometry | `src/dft/prepared_system.cpp` | `build_prepared_grids` |
| VV10 energy and potential | `src/dft/xc_grid.cpp`, `src/dft/ks_potential.cpp` | `evaluate_vv10`, `add_vv10` |
| VV10 position gradient | `src/dft/dft_gradient.cpp` | `compute_vv10_coordinate_gradient` |
| VV10 response kernel (TDDFT, SOSCF, stability, polarizability) | `src/dft/vv10_kernel.cpp`, `src/dft/ks_orbital_hessian.cpp` | `prepare_vv10_kernel`, `VV10Kernel::apply_batch`, `build_vv10_response_grid` |
| DFT entry point | `src/dft/main.cpp` | `main` |

### Dispersion Correction (D3)

**Why it is needed.** London dispersion is a correlation effect between
electrons that are far apart: instantaneous density fluctuations on one
fragment induce a dipole on the other, and the two attract. The energy falls
off as \(-C_6/r^6\). A semilocal functional sees only \(\rho\) and
\(\nabla\rho\) at one point. Two closed-shell fragments whose densities do not
overlap therefore get no dispersion at all from LDA or GGA, and hybrids add
only exact exchange, which has none either. The result is predictable: stacked
aromatics come out unbound, conformers that fold onto themselves come out too
high, and van der Waals complexes are underbound. Hartree-Fock has the same
gap. That is why He\(_2\) in §24 is unbound.

Grimme's D3 adds the missing term after the fact, as an explicit pairwise sum
over atoms. Nearly every routine DFT geometry, conformer search or interaction
energy is run with it (or with its successor D4).

**The two-body energy.** With Becke-Johnson (BJ) damping,

\[
E_\text{disp}^{(2)} = -\sum_{A<B} \sum_{n=6,8} s_n
\frac{C_n^{AB}}{r_{AB}^n + \left(a_1 R_0^{AB} + a_2\right)^n},
\qquad R_0^{AB} = \sqrt{C_8^{AB}/C_6^{AB}} .
\]

The damping replaces the \(1/r^n\) singularity by a finite constant at short
range, where the functional already describes the interaction and the
asymptotic form would double-count it. The original **zero damping**
multiplies each term by \(1/\bigl(1 + 6\,(r_{AB}/s_{r,n}R_0^{AB})^{-\alpha_n}\bigr)\)
(\(\alpha_6 = 14\), \(\alpha_8 = 16\)), which takes the term to zero at short
range. That gives a small spurious repulsive force at intermediate distances,
which is why BJ is the usual recommendation. The scaling factors
\(s_6, s_8\) and the damping parameters (\(a_1, a_2\) for BJ, \(s_{r,6}\) for
zero damping) are fitted per functional. Different functionals miss different
amounts of mid-range correlation, so D3 parameters are a property of the
functional: there is no "D3 for any functional".

**Where the C\(_6\) comes from.** The coefficients are not constants per
element. A carbon atom in an alkane is less polarizable than a carbon atom
in an alkyne. D3 captures this through a fractional **coordination number**

\[
\text{CN}_A = \sum_{B\neq A}
\frac{1}{1 + \exp\!\left[-k_1\left(k_2\,\frac{R_A^\text{cov} + R_B^\text{cov}}{r_{AB}} - 1\right)\right]},
\qquad k_1 = 16,\ k_2 = 4/3,
\]

a smooth count of bonded neighbours. For each element pair there are up to
five reference \(C_6\) values, computed by TDDFT on small hydrides at known
coordination numbers. The \(C_6\) actually used is a Gaussian-weighted
interpolation between them:

\[
C_6^{AB} = \frac{\sum_{ij} C_{6,\text{ref}}^{AB}(i,j)\, L_{ij}}{\sum_{ij} L_{ij}},
\qquad
L_{ij} = \exp\!\left[-k_3\left((\text{CN}_A - \text{CN}_A^i)^2 + (\text{CN}_B - \text{CN}_B^j)^2\right)\right],
\]

with \(k_3 = 4\). Then \(C_8^{AB} = 3\,C_6^{AB}\sqrt{Q_A Q_B}\), where \(Q_A\)
comes from tabulated \(\langle r^4\rangle/\langle r^2\rangle\) expectation
values. The reference table holds about 32 000 pairwise values. It is the
bulk of any D3 implementation, and it is why Planck links a library instead
of retyping it.

**The three-body term.** The optional Axilrod-Teller-Muto (ATM) term adds,
for each triple of atoms,

\[
E^{ABC} = C_9^{ABC}\,
\frac{3\cos\theta_a\cos\theta_b\cos\theta_c + 1}{\left(r_{AB}\, r_{BC}\, r_{CA}\right)^3},
\qquad C_9^{ABC} \approx \sqrt{C_6^{AB} C_6^{BC} C_6^{CA}},
\]

damped and scaled by \(s_9\). It is repulsive for compact, near-equilateral
triples and small for molecules. It matters in dense systems: molecular
crystals and large supramolecular complexes.

**Why it enters like nuclear repulsion.** Everything above depends on the
atomic numbers and positions and on nothing else. There is no density in it,
so D3 adds nothing to the Fock matrix and does not change the orbitals. It is
one scalar per geometry, exactly like \(E_{nuc}\), and one
\(N_\text{atoms}\times 3\) gradient. Adding a constant to every SCF iteration's energy leaves the SCF convergence
untouched. Semi-numerical frequencies inherit it automatically from the
gradients, while analytic KS Hessians add its second-derivative block via
`DFT::Dispersion::hessian` (`src/dft/dispersion.cpp`, called from
`src/dft/ks_evaluator.cpp`).

The gradient is analytic but not trivial. \(C_6^{AB}\) depends on
\(\text{CN}_A\) and \(\text{CN}_B\), and each coordination number depends on
the positions of *every* atom. The chain rule therefore adds
\(\sum_C (\partial E/\partial \text{CN}_C)(\partial \text{CN}_C/\partial
\mathbf R_A)\) to the explicit \(\partial E/\partial r_{AB}\) terms. An
implementation that forgets it gets an energy that is right and a gradient
that is not.

**How Planck does it.** `dispersion d3bj | d3zero | d3bj-atm | d3zero-atm` in
`%begin_dft` selects the variant. The energy and gradient come from
simple-dftd3, Grimme's reference implementation (LGPL, fetched at build
time), through `DFT::Dispersion::compute` (and `DFT::Dispersion::hessian` for
analytic KS Hessians) in `src/dft/dispersion.cpp`. It is called in three places:

- once per `run_ks_scf_scaffold` call, before the SCF loop. The value is added
  to the RKS and UKS totals next to `_nuclear_repulsion`;
- once in `compute_analytic_ks_gradient`, next to the HF-like and XC terms
  (§14);
- once in the analytic KS Hessian path (`src/dft/ks_evaluator.cpp`), adding
  the dispersion Hessian block via central differences of `Dispersion::compute_at`.

Every DFT energy goes through the scaffold, every KS gradient goes through
`compute_analytic_ks_gradient`, and analytic KS Hessians call
`Dispersion::hessian`, so those three call sites cover every workflow. Both read
`_molecule._standard`, the same frame as the rest of the gradient, and nothing
is cached between geometries. The energy is printed as `Dispersion Energy :`,
already included in `DFT Energy :`.

The functional's parameter set is looked up by name. `parameter_set_name`
derives it from the resolved libxc ids, so the built-in aliases and raw libxc
names behave the same way. A combined functional names itself
(`hyb_gga_xc_cam_b3lyp` → `camb3lyp`). A matching exchange/correlation pair
gives the shared name (`pbe` + `pbe` → `pbe`), and B88 with LYP or P86 gives
`blyp` or `bp86`. Anything else, LDA for example, is rejected with an error
naming both functionals. `dispersion_functional` overrides the derivation.
Two traps worth knowing:

- libxc's `b3lyp` is the VWN-RPA (Gaussian) variant, while simple-dftd3's
  `b3lyp` names the VWN5 one. Their D3 parameters are identical, so the name
  mismatch is harmless. It is still the kind of thing to check rather than
  assume.
- A D3 term that silently comes out as zero looks like a valid result. PySCF's
  D3 wrapper does exactly this for an unknown name (Planck's reference script
  had to assert against it). Planck turns every lookup failure into an error.

**What it does to numbers.** Water/STO-3G with B3LYP-D3(BJ) gets
\(-5.74\times10^{-4}\) Eh of dispersion, all of it intramolecular. The PBE
water dimer gets \(-1.38\times10^{-3}\) Eh (\(-0.87\) kcal/mol) in total, and
PBE0-D3(0) benzene \(-3.11\times10^{-3}\) Eh (\(-1.95\) kcal/mol). These are
small next to total energies. They are not small next to the interaction
energies and conformer gaps D3 exists to correct, which are typically a few
kcal/mol. In the water-dimer gradient D3 contributes up to
\(1.2\times10^{-4}\) Ha/Bohr, comparable to the force threshold at which a
geometry optimization stops, so it moves the optimized structure.

Validation, against PySCF `mf.disp` over a separately built simple-dftd3
release: D3 energies agree to every printed digit, totals to \(3\times10^{-11}\)
Eh, and the dimer gradient to \(8.2\times10^{-10}\) Ha/Bohr per component,
also with symmetry reorientation on. The dimer geometry optimization lands
\(1.0\times10^{-8}\) Eh above PySCF's tightly converged optimum. Full record:
`docs/DISPERSION_D3.md`.

### D4: Charge-Dependent Dispersion

D4 keeps D3's form, a damped \(-C_6/r^6 - C_8/r^8\) sum over atom pairs
plus a three-body term, and changes where the \(C_6\) come from. In D3 they
depend on each atom's coordination number only. In D4 they also depend on
its **partial charge**: an atom that has given away electrons is less
polarizable, so it disperses less. The \(C_6\) are built by Casimir-Polder
integration of reference polarizabilities, each scaled by a charge-dependent
factor, so a cation's dispersion really is weaker than the neutral's.

The charges come from an electronegativity-equilibration (EEQ) model:
minimize a quadratic in the charges, with atomic electronegativities and
hardnesses and a Coulomb coupling, subject to the charges summing to the
molecule's total charge. That is one linear solve, of size
\((N+1)\times(N+1)\) with the constraint as a Lagrange multiplier, per
geometry. It is why D4 needs LAPACK and why Planck must pass the
molecular charge. The charges never use the SCF density; that is D4's design,
so the term is still a function of the geometry and the total charge only,
and it plugs into the same three call sites D3 uses (SCF, gradient, and
analytic KS Hessian).

In Planck, `dispersion d4` calls dftd4 (v4.3.1) through the same
`Dispersion::compute`, with the ATM three-body term on as dftd4 defaults.
On the water cation the D4 term is \(-1.51\times10^{-4}\) Eh against
\(-2.95\times10^{-4}\) for neutral water at the same geometry, the charge
dependence D3 cannot see. Validated against the dftd4 program to all 14
printed digits and against PySCF for the KS part. Full record:
`docs/DISPERSION_D4.md`.

### VV10 Nonlocal Correlation

**A different answer to the same problem.** D3 adds dispersion after the
fact, from atom pairs and tabulated \(C_6\) coefficients. VV10 (Vydrov and
Van Voorhis, 2010) builds it into the functional instead, as a correlation
energy that couples the density at two points:

\[
E_c^{nl} = \sum_i w_i \rho_i \Big[\beta + \tfrac12 \sum_j w_j \rho_j\, \Phi_{ij}\Big],
\qquad
\Phi_{ij} = -\frac{3}{2\, g_i\, g_j\, (g_i + g_j)},
\]

\[
g_i = \omega_0(\mathbf r_i)\, R_{ij}^2 + \kappa(\mathbf r_i),\quad
\omega_0 = \sqrt{C\,\frac{|\nabla\rho|^4}{\rho^4} + \frac{4\pi}{3}\rho},\quad
\kappa = b\,\frac{3\pi}{2}\Big(\frac{\rho}{9\pi}\Big)^{1/6},\quad
\beta = \frac{1}{32}\Big(\frac{3}{b^2}\Big)^{3/4}.
\]

\(\omega_0\) is a local excitation frequency, so \(\Phi\) is a model of two
fluctuating dipoles at \(\mathbf r_i\) and \(\mathbf r_j\); at large
\(R_{ij}\) it decays as \(R^{-6}\), the London form. \(b\) sets the
short-range damping and \(C\) the gradient correction; libxc supplies both
for each functional (ωB97M-V, B97M-V and ωB97X-V: \(b = 6.0\), \(C = 0.01\)).
\(\beta\) makes the energy vanish for the uniform gas.

**Why it gets its own grid.** The double sum costs \(O(N_{grid}^2)\), so
VV10 runs on a coarser grid than the semilocal XC. Planck uses
`pyscf-nwchem-2.13@normal`, which is PySCF's `nlcgrids` default (level 3,
NWChem pruning) point for point, built next to the main grid in
`build_prepared_grids`. Points with \(\rho < 10^{-8}\) are dropped on both
sides, following PySCF's `_vv10nlc`.

**Potential.** Differentiating \(E_c^{nl}\) with respect to \(\rho_i\) and
\(\sigma_i\) gives per-point \(v_\rho\) and \(v_\sigma\) of exactly the GGA
shape. So `evaluate_vv10` returns those two arrays for the *total* density,
and the ordinary `assemble_xc_matrix` turns them into one AO matrix, added
to both spins. No new matrix code is needed; the only new kernel is the
double sum, threaded over outer points with a fixed-order inner sum, so it
is thread-count invariant. Under `planck-mpi` each rank takes a slice of
the outer points and the energy and matrix reduce with the semilocal ones.

**Gradient.** The VV10 grid moves with the atoms, so the gradient has two
parts:

1. Everything a GGA term on a moving grid already has (basis-function
   motion, the density at moving points, the grid-weight derivatives),
   obtained by calling the ordinary XC nuclear gradient on the VV10 grid
   with VV10's \(v_\rho\), \(v_\sigma\) and the weight derivative
   \(\partial E/\partial w_i = \rho_i(\beta + F_i)\), where \(F_i\) is
   the inner sum.
2. The kernel's explicit dependence on the point positions through
   \(R_{ij}^2\) (`compute_vv10_coordinate_gradient`). Each point moves with
   its owner atom, so pairs on the same atom move rigidly and drop out:

\[
\frac{\partial E}{\partial \mathbf R_A} \mathrel{+}=
\sum_{i\in A} w_i\rho_i \sum_{j\notin A} w_j\rho_j\,
\frac{\partial\Phi_{ij}}{\partial R_{ij}^2}\; 2(\mathbf r_i - \mathbf r_j).
\]

Neither part needs orbital response, for the same reason as any KS
gradient. Energies match PySCF to every printed digit and gradients to
\(\le 1.5\times10^{-9}\) Ha/Bohr, on water, C1 H2O2 and the C1 water cation.
Full record: `docs/META_GGA_SCOPE.md` step 4.

**Response kernel (second functional derivative).** Linear-response
workflows (TDDFT, static polarizability, stability analysis, and SOSCF)
require the action of the second functional derivative of \(E_c^{nl}[\rho]\)
on a trial total density perturbation \(\delta\rho = \delta\rho_\alpha +
\delta\rho_\beta\) and its gradient \(\nabla\delta\rho\) (with
\(\delta\sigma = 2\nabla\rho_0\cdot\nabla\delta\rho\)). Because
\(E_c^{nl}\) depends only on the total density, the response potential is
identical for both spin channels; closed-shell triplet perturbations
(\(\delta\rho_\alpha = -\delta\rho_\beta \implies \delta\rho = 0\)) and
antisymmetric \((A - B)\) perturbations receive identically zero
contribution.

Differentiating the SCF potential
\(v_{\rho,i} = \beta + F_i + \rho_i(U_i\kappa_{\rho,i} + W_i\omega_{\rho,i})\)
and \(v_{\sigma,i} = \rho_i W_i \omega_{\sigma,i}\) with respect to the
density splits the second variation cleanly into a **local** \(O(N)\) part
(depending on ground-state sums \(F_i, U_i, W_i\) and second-derivative sums
\(A_i = \sum_j w_j\rho_j \Phi_{g_i g_i}\),
\(B_i = \sum_j w_j\rho_j R_{ij}^2 \Phi_{g_i g_i}\),
\(C_i = \sum_j w_j\rho_j R_{ij}^4 \Phi_{g_i g_i}\), precomputed once) and a
**symmetric \(3\times 3\) nonlocal pair operator**:

\[
\begin{pmatrix} \delta F_i^{nl} \\ \delta U_i^{nl} \\ \delta W_i^{nl} \end{pmatrix}
= \sum_j
\begin{pmatrix}
\Phi & \Phi_{g_j} & R_{ij}^2 \Phi_{g_j} \\
\Phi_{g_i} & \Phi_{g_i g_j} & R_{ij}^2 \Phi_{g_i g_j} \\
R_{ij}^2 \Phi_{g_i} & R_{ij}^2 \Phi_{g_i g_j} & R_{ij}^4 \Phi_{g_i g_j}
\end{pmatrix}
\begin{pmatrix} w_j \delta\rho_j \\ w_j \rho_j \delta\kappa_j \\ w_j \rho_j \delta\omega_j \end{pmatrix},
\qquad K_{ji} = K_{ij}^T,
\]

with \(\delta F_i = \delta F_i^{nl} + U_i\delta\kappa_i + W_i\delta\omega_i\),
\(\delta U_i = \delta U_i^{nl} + A_i\delta\kappa_i + B_i\delta\omega_i\),
and \(\delta W_i = \delta W_i^{nl} + B_i\delta\kappa_i + C_i\delta\omega_i\).
The resulting per-point potential variations \(\delta v_{\rho,i}\) and
\(\delta v_{\sigma,i}\) project back into the AO basis through the same
GGA-shaped contraction \(\delta V = Z + Z^T\) used by `RKSXCKernel`,
combining \(w_i \delta v_{\rho,i}\) on \(\phi_\mu\phi_\nu\) with
\(w_i(2\delta v_{\sigma,i}\nabla\rho_0 + 2 v_{\sigma,i}\nabla\delta\rho)\)
on \(\phi_\mu\nabla\phi_\nu + \nabla\phi_\mu\phi_\nu\).

A subtle point at stationary points of the density (\(\nabla\rho = 0\), such
as nuclei or symmetry centers): \(\omega_0 = \sqrt{C\sigma^2/\rho^4 +
\frac{4\pi}{3}\rho}\) has **no singularity** at \(\sigma = 0\). Writing the
derivatives directly as

\[
\frac{\partial\omega_0}{\partial\sigma} = \frac{C\sigma}{\omega_0\rho^4},
\qquad
\frac{\partial^2\omega_0}{\partial\sigma^2}
= \frac{C}{\omega_0\rho^4} - \frac{C^2\sigma^2}{\omega_0^3\rho^8}
\]

avoids the removable \(0/0\) that arises when dividing \(C\sigma^2/\rho^4\)
by \(\sigma\), keeping every derivative \(C^\infty\) smooth with no
branching.

**Physics conservation and fast evaluation.** Several seemingly attractive
shortcuts break exact constraints of VV10: dropping the nonlocal sum
(keeping only the \(O(N)\) local terms) gives a ~28% error on water and
violates the uniform-electron-gas cancellation and translational sum rule;
evaluating local terms on the fine SCF grid and nonlocal terms on a coarse
grid breaks that same local–nonlocal cancellation; substituting the rVV10
kernel shifts the response by ~8–11% because rVV10 alters the
\((\rho/\rho')^{1/12}\) cross-factor; imposing a distance cutoff breaks
\(C_6/R^6\) dispersion; and global low-rank compression fails because
\(\Phi_{ij}\) has a sharp diagonal ridge \(\sim -3/(4\kappa_i^3)\) at
\(R_{ij} \to 0\).

Planck's `VV10Kernel` (`src/dft/vv10_kernel.cpp`,
`docs/VV10_RESPONSE_SCOPE.md` Part B) therefore evaluates the **exact second
variation of one consistent discretized functional** in fp64:

1. **Consistent coarse grid (`inner == outer`).** Both the local and
   nonlocal terms live on the same PySCF NWChem-pruned response grid
   (level 1 for TDDFT, stability, and polarizability, \(\le 0.007\) meV
   error vs. level 3; level 0 for SOSCF, \(\le 0.07\) meV) with a symmetric
   density mask (`ρ >= 1e-6`).
2. **Symmetric tree-to-tree \(\mathcal{H}\)-matrix split.** Active points
   are organized into a median-split binary cluster tree retaining all
   internal nodes, classified top-down under standard admissibility
   \(\max(\text{diam}(u), \text{diam}(v)) \le \eta\,\text{dist}(u, v)\)
   (\(u \le v\), `docs/VV10_HMATRIX_TREE_SCOPE.md`):
   - *Near-field* leaf pairs (\(A \le B\)) run the exact damped
     \(3\times 3\) kernel in fp64 over upper-triangle tiles, interleaved
     across all trial vectors in the batch. On small molecules where all
     leaves are adjacent, this reduces directly to an exact tiled loop.
   - *Far-field* admissible parent-node pairs (\(u < v\)) are compressed
     **once** during `prepare_vv10_kernel` by pivoted ACA on the physically
     weighted \(3|u|\times 3|v|\) damped kernel so that
     \(K_{uv} \approx U_{uv} V_{uv}^T\) and \(K_{vu} = V_{uv} U_{uv}^T\),
     prioritizing the largest point-pair blocks within a configurable
     far-field memory budget (`max_far_memory_mb = 512`, demoting excess
     small blocks to near-field so memory bandwidth never saturates).
     During `apply_batch`, far-field BLAS-3 GEMMs accumulate level by level
     across disjoint same-depth tree nodes into a single `Y_far` buffer
     (lock-free, deterministic at any thread count, and \(1\times\) scratch
     RAM), preserving exact symmetry
     (\(|\langle a|K|b\rangle - \langle b|K|a\rangle| < 10^{-20}\)) and
     exact \(C_6/R^6\) asymptotics. In the asymptotic far field
     (\(R \gtrsim 12\) bohr, where \(\kappa\)-damping vanishes), the
     \(3\times 3\) kernel reduces analytically to the linearized
     Casimir–Polder polarizability interaction
     \(-\frac{3}{\pi}\int_0^\infty du\,\delta\alpha(\mathbf r,iu)\,
     \delta\alpha'(\mathbf r',iu)/R^6\).

Verified on water \(\omega\)B97M-V/6-31G\* against central differences of
`evaluate_vv10` (`1.1e-9` relative), exact symmetry (`3.7e-21` direct,
`5.3e-22` octree), water-dimer octree vs. direct (`3e-6` meV), and PySCF
2.15.0 TDDFT with `exclude_nlc = False` (`≤ 0.0017` meV on all four singlets
and triplets); on benzene L1 (`40,104` active points), the tree-to-tree
\(\mathcal{H}\)-matrix cuts far-field storage from ~2.8 GB to `512 MB` and
beats L1 direct at every batch size (`0.84 s` vs. `1.04 s` at \(k=1\),
`5.77 s` vs. `6.76 s` at \(k=18\), `12.33 s` vs. `15.54 s` at \(k=36\),
`0.00000` meV error).

### TD-DFT / Linear Response

**What is implemented**

Planck provides a TDDFT excited-state solver for `planck-dft` via
`calculation tddft` (aliases: `td-dft`, `linearresponse`, `lr`) on top of the
converged Kohn-Sham reference. The current implementation supports:

- closed-shell **RKS** singlet and triplet response
- open-shell **UKS** spin-conserving response
- **full Casida** response as the default solver
- optional **TDA** response via `lr_method tda`
- Hartree coupling
- exact exchange for global hybrids (B3LYP, PBE0) and for erf range-separated
  hybrids (HSE06, CAM-B3LYP, \(\omega\)B97X), with full-range and short-range
  coefficients read from the same accessors as the SCF
- semilocal XC response kernels \(f_{xc}\) for the supported LDA, GGA, and
  meta-GGA libxc functionals (via analytic libxc second derivatives) and the
  nonlocal VV10 response kernel (`VV10Kernel`); double hybrids are refused

The implementation is still intentionally compact and dense-matrix based, but
it is no longer limited to the original RKS singlet TDA scaffold.

**Theory**

TD-DFT in Planck is formulated in the usual Kohn-Sham orbital-rotation basis.
Starting from a converged KS determinant, we consider first-order amplitudes
that mix occupied orbitals \(i,j,\dots\) with virtual orbitals
\(a,b,\dots\).  In that basis, the linear-response problem is written in terms
of forward and backward amplitudes \(X\) and \(Y\):

\[
\begin{pmatrix}
A & B \\
B & A
\end{pmatrix}
\begin{pmatrix}
X \\
Y
\end{pmatrix}
=
\omega
\begin{pmatrix}
1 & 0 \\
0 & -1
\end{pmatrix}
\begin{pmatrix}
X \\
Y
\end{pmatrix}
\]

The diagonal orbital-energy-gap part is simple:

\[
A_{ia,jb}^{(0)} = \delta_{ij}\delta_{ab}(\varepsilon_a - \varepsilon_i),
\qquad
B_{ia,jb}^{(0)} = 0
\]

Everything interesting is in the interaction kernel.  In Planck, each matrix
element is built from three physical pieces:

1. Coulomb (Hartree) response
2. exact-exchange response for hybrids (global and range-separated)
3. semilocal XC-kernel response \(f_{xc}\)

So the working matrices are

\[
A = A^{(0)} + K^{J} + K^{x,\mathrm{hyb}} + K^{xc},
\qquad
B = B^{J} + B^{x,\mathrm{hyb}} + B^{xc}
\]

For a closed-shell RKS reference, Planck then spin-adapts these spatial-orbital
blocks into singlet and triplet channels.

For **singlets**, the Coulomb term survives and carries the familiar factor of
two:

\[
A^{S}_{ia,jb}
= \delta_{ij}\delta_{ab}(\varepsilon_a - \varepsilon_i)
+ 2(ia|jb)
- c_x(ij|ab)
+ K^{S,xc}_{ia,jb}
\]

\[
B^{S}_{ia,jb}
= 2(ia|bj)
- c_x(ib|aj)
+ L^{S,xc}_{ia,jb}
\]

where \(c_x\) is the global-hybrid exact-exchange fraction.  Here
\(K^{S,xc}\) and \(L^{S,xc}\) are the singlet-projected semilocal XC-kernel
contributions.

For a range-separated hybrid, each exchange integral becomes a sum over
kernels, \(c_x(pq|rs) \to c_{fr}(pq|rs) + c_{sr}(pq|rs)_{\mathrm{erfc},\omega}\),
using the same full-range and short-range coefficients the SCF uses. No
extra XC-kernel term is added, because libxc's \(f_{xc}\) for the functional
already contains the screened DFT exchange. Note the index pattern in \(B\):
exchange is \((ib|ja)\), not \((ia|jb)\). Swapping them leaves TDA untouched
(TDA has no \(B\)) but shifts full-Casida hybrid roots by meV. That is exactly
the defect Planck carried until hybrid TDDFT was gated against PySCF (B3LYP
root 3 was off by 7.5 meV). The matrix-free solver has no \(B\) to index: it
builds exchange from a trial density, symmetric for \(A+B\) and antisymmetric
for \(A-B\). Functionals whose short-range kernel is
Yukawa or Gaussian rather than erf are rejected in every workflow. See
`docs/TDDFT.md`.

For **triplets**, the Coulomb contribution drops out after spin adaptation, so
only exchange and spin-dependent XC-kernel terms remain:

\[
A^{T}_{ia,jb}
= \delta_{ij}\delta_{ab}(\varepsilon_a - \varepsilon_i)
- c_x(ij|ab)
+ K^{T,xc}_{ia,jb}
\]

\[
B^{T}_{ia,jb}
= - c_x(ib|aj)
+ L^{T,xc}_{ia,jb}
\]

This is why triplet roots can sit much lower than singlets built from the same
orbital pair: the repulsive Hartree response is absent in the triplet channel.

For **UKS**, Planck does not attempt a singlet/triplet spin adaptation.
Instead, it keeps separate alpha and beta excitation spaces and builds the full
spin-conserving block problem

\[
\begin{pmatrix}
A^{\alpha\alpha} & A^{\alpha\beta} \\
A^{\beta\alpha}  & A^{\beta\beta}
\end{pmatrix},
\qquad
\begin{pmatrix}
B^{\alpha\alpha} & B^{\alpha\beta} \\
B^{\beta\alpha}  & B^{\beta\beta}
\end{pmatrix}
\]

The same-spin blocks contain Coulomb, hybrid exchange, and XC-kernel terms.
The opposite-spin blocks contain Coulomb and XC-kernel coupling, but no exact
exchange term because there is no alpha-beta Fock exchange in a standard
spin-separated KS reference.

The semilocal kernel enters through the functional derivative

\[
f_{xc}^{\sigma\tau}(\mathbf r,\mathbf r')
= \frac{\delta v_{xc}^{\sigma}(\mathbf r)}
       {\delta \rho_{\tau}(\mathbf r')}
\]

For LDA this depends only on the local spin densities. For GGA it also depends
on the density gradients, and for meta-GGA on the kinetic-energy density
\(\tau\). Rather than differentiating the assembled XC AO matrix numerically
(which breaks on discontinuous range-separated potentials such as wPBEh/HSE),
Planck builds the **analytic** second-derivative kernel
(`prepare_uks_xc_kernel` and `kernel->apply_batch` in
`src/dft/analytic_hessian.cpp`, called by the orbital-Hessian products in
`src/dft/ks_orbital_hessian.cpp`, backed by libxc's analytic
`evaluate_{lda,gga,mgga}_fxc`), applying \(f_{xc}\) to the trial transition
densities and projecting back into the occupied-virtual MO basis.

With `lr_method casida`, Planck solves the full response problem through the
standard symmetric Casida transformation.  Defining
\(S = A - B\) and \(T = A + B\), the code forms the Hermitian problem

\[
S^{1/2} T S^{1/2} F = \omega^2 F
\]

then reconstructs \(X\) and \(Y\) from the transformed eigenvectors.  This is
why the full-Casida path still reduces to a real symmetric diagonalization once
\(A-B\) is positive definite.

With `lr_method tda`, the backward amplitudes are discarded,
\(Y = 0\), and only the Hermitian \(A\) block is diagonalized:

\[
A X = \omega X
\]

The TDA is cheaper and often qualitatively reasonable, but it neglects
de-excitation coupling and therefore does not reproduce the full Casida roots
exactly.

Once a root is found, Planck builds the transition dipole from the
occupied-virtual dipole blocks:

\[
\boldsymbol{\mu}^{(k)}_{\mathrm{tr}}
= \sum_{ia} (X^{(k)}_{ia} + Y^{(k)}_{ia})\,\langle i|\hat{\mathbf r}|a\rangle
\]

For spin-adapted closed-shell singlets, Planck applies the conventional
\(\sqrt{2}\) factor when converting from the spatial-orbital amplitudes to the
transition dipole. Closed-shell triplet roots therefore carry zero electric
dipole oscillator strength in the current report. The oscillator strength is
reported as

\[
f_k = \frac{2}{3}\,\omega_k\,\left|\boldsymbol{\mu}^{(k)}_{\mathrm{tr}}\right|^2
\]

with \(\omega_k\) in Hartree and \(\boldsymbol{\mu}_{\mathrm{tr}}\) in atomic
units.

**How `nroots` and `root` work**

The TDDFT eigenproblem is built in a finite occupied-virtual excitation space.
If there are \(N_{\mathrm{exc}}\) spin-adapted or spin-resolved single
excitations after the RKS/UKS block construction, then the dense response
matrix has dimension \(N_{\mathrm{exc}}\), and at most that many positive
excitation energies can be returned.  Planck exposes two user controls:

- `nroots` (aliases: `lr_nstates`, `tddft_nstates`, `nstates`) asks the solver
  to compute the lowest \(n\) roots
- `root` asks the report layer to keep only one specific 1-based root index

Mathematically, if the requested number of states is
\(n_{\mathrm{req}}\) and the requested printed root is
\(r_{\mathrm{req}}\), Planck chooses the number of roots to solve as

\[
n_{\mathrm{solve}}
= \min\!\left(N_{\mathrm{exc}},
\max\!\left(n_{\mathrm{req}}, \max(r_{\mathrm{req}}, 1)\right)\right)
\]

This rule is important.  A request such as `nroots 3` means "compute the three
lowest roots and report all three."  A request such as `root 5` means "even if
the default state count is smaller, solve at least five roots so that root 5
actually exists, then print only root 5."  In other words, `root` is a
selection filter on top of the solved manifold, not a different eigenproblem.

After diagonalization, Planck sorts the accepted positive-energy roots by
increasing \(\omega_k\), assigns user-facing root numbers \(1,2,\dots\), and
stores for each root

\[
\left\{\omega_k,\; \omega_k(\mathrm{eV}),\; \lambda_k(\mathrm{nm}),\;
f_k,\; \boldsymbol{\mu}^{(k)}_{\mathrm{tr}}\right\}
\]

The selected `root` is then taken from that sorted list.  This is why the
printed root index remains the physical excitation ordering rather than being
renumbered to 1 when only one state is reported.

For the full Casida path, the code solves a symmetric eigenproblem in
\(\omega^2\), discards non-positive \(\omega^2\), reconstructs \(X\) and \(Y\),
and accepts the lowest positive \(\omega\) values until
\(n_{\mathrm{solve}}\) roots have been collected.  For the TDA path, the code
simply takes the lowest \(n_{\mathrm{solve}}\) eigenpairs of \(A\).

**Wavelengths, oscillator strengths, and UV-Vis spectra**

Each discrete TDDFT excitation corresponds to a stick in the absorption
spectrum.  Planck converts the excitation energy from Hartree to eV and to a
vacuum wavelength through

\[
\omega_k(\mathrm{eV}) = \omega_k(\mathrm{Eh}) \times 27.211386\ldots
\]

\[
\lambda_k(\mathrm{nm}) = \frac{1239.841984\ldots}{\omega_k(\mathrm{eV})}
\]

The quantity reported in the TDDFT root table is the electric-dipole
oscillator strength

\[
f_k = \frac{2}{3}\,\omega_k\,\left|\boldsymbol{\mu}^{(k)}_{\mathrm{tr}}\right|^2
\]

so the raw theoretical absorption spectrum is a sum of delta functions,

\[
I(E) = \sum_k f_k\,\delta(E - \omega_k)
\]

which is not directly plottable as a smooth experimental-looking UV-Vis band
shape.  Planck therefore broadens each discrete line with a Gaussian of fixed
width \(\sigma\) in eV.  The plotted spectrum on the energy grid is

\[
I_{\sigma}(E)
= \sum_k f_k
\exp\!\left[
-\frac{1}{2}\left(\frac{E-\omega_k(\mathrm{eV})}{\sigma}\right)^2
\right]
\]

The implementation currently uses a fixed width of
\(\sigma = 0.150\ \mathrm{eV}\) and evaluates this broadened spectrum on a
uniform 400-point energy grid spanning the solved roots with a small margin.
The resulting table is written to `*.uvvis.dat` with columns
\(E\) (eV), \(\lambda\) (nm), and intensity (arbitrary units).  The units are
"arbitrary" because Planck is reporting a broadened stick spectrum suitable for
visualization, not an absolute molar absorptivity.

Two practical details follow from that construction:

1. The UV-Vis curve is built from **all solved roots**, not only from the
   optionally selected printed `root`.  If the user asks for `root 2`, Planck
   still uses the whole solved manifold when generating the broadened spectrum.
2. The peak heights in the broadened curve are controlled jointly by the
   oscillator strengths \(f_k\) and by the chosen broadening \(\sigma\).  A
   dark state with very small \(f_k\) contributes negligibly even if its
   excitation energy lies in the plotted window.

**Code path**

`src/dft/tddft.cpp` — `run_linear_response()` (reporting in `src/dft/report.cpp`)

The solver reuses the converged KS reference already built by the SCF scaffold:

1. confirm the reference is converged and resolve the spin channel requested by
   `lr_spin`
2. split the converged MO coefficients into occupied and virtual blocks for the
   active spin space or spaces
3. build the operator that applies \(A+B\) and \(A-B\) to trial vectors
   (`build_spin_conserving_ks_hessian`): direct \(J\) and \(K\) of the trial
   densities, no stored integral tensor
4. add the semilocal XC response on the numerical grid with the analytic
   \(f_{xc}\) kernel (`prepare_uks_xc_kernel` + `kernel->apply_batch`)
5. choose the solved root count from the excitation-space dimension,
   `nroots`, and optional `root`
6. grow a subspace of trial vectors until those roots converge
   (`solve_response_iteratively`); the small projected problem is the TDA or
   the Casida transformed eigenproblem above
7. build transition dipoles from AO dipole integrals transformed to the
   occupied-virtual MO basis
8. convert each accepted root into excitation energies in Hartree/eV,
   wavelengths in nm, and oscillator strengths
9. optionally filter the printed report to the selected `root`, while keeping
   the physical root index
10. build a Gaussian-broadened UV-Vis spectrum from the solved roots, write
    `*.uvvis.dat`, and print the peak summary plus dominant
    occupied \(\rightarrow\) virtual configurations for each reported root

The report printed by `print_linear_response_report()` includes the root index,
excitation energy in Hartree and eV, oscillator strength, Cartesian transition
dipole components, the dipole norm in Debye, and the three largest
configuration weights.  The UV-Vis helper `print_uvvis_spectrum_report()`
then writes the broadened spectrum file and prints the strongest broadened
peaks in energy and wavelength units.

---

## 23. Polarizable Continuum Solvation (C-PCM)

Planck implements a conductor-like polarizable continuum model (C-PCM) for
HF (RHF/UHF) and KS-DFT (RKS/UKS): energies, analytic gradients, geometry
optimization and frequencies, in the Cartesian and spherical bases. The solvent is
treated as a structureless dielectric medium of relative permittivity
\(\varepsilon\) that surrounds a molecule-shaped cavity. The solute polarizes
the dielectric; the polarized dielectric back-polarizes the solute via a
*reaction field*, which is added self-consistently to the Fock or Kohn-Sham
matrix during the SCF iterations.

The electrostatic model and self-consistent coupling described below are
general PCM ideas. The implementation-file list, input syntax, and current
limitations remain Planck-specific.

Implementation files:

- `src/solvation/pcm.{h,cpp}` — cavity construction, surface-charge solver,
  reaction-field assembly, and the cavity terms of the gradient
- `src/integrals/os.cpp` — point-charge integrals and their nuclear gradient
- `src/scf/scf.cpp` — RHF/UHF reaction-field coupling inside the SCF loop
- `src/dft/ks_scf.cpp` — RKS/UKS reaction-field coupling
- `src/gradient/gradient.cpp` — `pcm_gradient`, the PCM term of every SCF/KS gradient
- `src/opt/geomopt.cpp`, `src/freq/hessian.cpp` — the cavity rebuilt at each geometry
- `src/io/io.cpp` — `%begin_pcm` block parser

### The Apparent-Surface-Charge Picture

In an apparent-surface-charge (ASC) formulation, the polarization of the
dielectric is represented by a layer of charges \(q_i\) that lives on the
boundary \(\Gamma\) of the molecular cavity. Each surface element (tessera)
\(i\) has position \(\mathbf{s}_i\) and area \(a_i\). The reaction potential
felt by the solute is the Coulomb potential of these surface charges. Planck
smears each one into a normalized Gaussian of width \(\xi_i\) (see the cavity
section below), so

\[
\phi^{\text{rxn}}(\mathbf{r}) = \sum_i q_i\,\frac{\operatorname{erf}(\xi_i |\mathbf{r} - \mathbf{s}_i|)}{|\mathbf{r} - \mathbf{s}_i|},
\]

which is \(\sum_i q_i / |\mathbf{r} - \mathbf{s}_i|\) a few widths away from
the surface.

The surface charges respond to the *total* electrostatic potential
\(\phi^{\text{tot}}(\mathbf{s}_i)\) produced by the solute at each tessera —
nuclei plus electrons — through a linear surface integral equation. In C-PCM,
that integral equation reduces to a single dense linear system

\[
\mathbf{D}\,\mathbf{q} = -f(\varepsilon)\,\boldsymbol{\phi}^{\text{tot}},
\qquad
f(\varepsilon) = \frac{\varepsilon - 1}{\varepsilon},
\]

where \(\mathbf{D}\) is the *surface influence matrix* (Coulomb interaction
between tesserae) and \(f(\varepsilon)\) is the C-PCM dielectric scaling
factor of Barone and Cossi. It interpolates between vacuum
(\(\varepsilon \to 1\), \(f \to 0\), no polarization) and a perfect conductor
(\(\varepsilon \to \infty\), \(f \to 1\)). Klamt and Schüürmann's COSMO uses
\((\varepsilon - 1)/(\varepsilon + 1/2)\) instead. For water the two differ
by 0.6 %, about 7e-5 Eh of a typical small-molecule solvation energy. Planck
used the COSMO factor under the C-PCM name until the SWIG cavity landed;
PySCF's `C-PCM` uses \((\varepsilon - 1)/\varepsilon\).

Once the apparent charges are known, the reaction-field contribution to the
electronic energy is

\[
G^{\text{rxn}} = \tfrac{1}{2} \sum_i q_i \, \phi^{\text{tot}}(\mathbf{s}_i),
\]

and the *operator* that the solute electrons feel is

\[
\hat{V}^{\text{rxn}} = \sum_i q_i \int \frac{\chi_\mu^*(\mathbf{r})\,\chi_\nu(\mathbf{r})}{|\mathbf{r} - \mathbf{s}_i|}\,\mathrm{d}\mathbf{r}.
\]

In matrix form this is a weighted sum of one-electron nuclear-attraction-like
integrals against unit Gaussian charges at the tesserae (with
\(\operatorname{erf}(\xi_i r)/r\) in place of \(1/r\)). The Obara-Saika
primitive `_os_nuclear_primitive` handles a Gaussian charge of exponent
\(\eta = \xi^2\) with one scale factor \(s = \eta/(\zeta + \eta)\), where
\(\zeta\) is the primitive pair's exponent. In the point-charge recurrence,
\(\mathbf{P}-\mathbf{C}\) becomes \(s(\mathbf{P}-\mathbf{C})\), the \((m+1)\)
term of the \(a/2\zeta\) step is scaled by \(s\), the Boys argument by \(s\),
and the prefactor by \(\sqrt{s}\). A point charge is \(s = 1\).
`_compute_external_charge_attraction` takes the exponent from
`ExternalCharge::exponent` (0 means a point charge).

These integrals are evaluated per *shell* pair, not per Cartesian component
pair (`nuclear_vrr_accumulate` and `nuclear_block_from_slice` in
`os.cpp`). For one primitive pair and one charge, the vertical recurrence
\((\mathbf{a}+\mathbf{b}\,|\,0)^{(0)}\) does not depend on how the angular
momentum is split between the two shells. The horizontal recurrence that
splits it is linear, with a fixed \(\mathbf{A}-\mathbf{B}\). So the
\(m = 0\) slices are summed over primitives first (and over charges, when
a summed matrix is wanted), and the horizontal step runs once per shell
pair. The component normalizations are applied at the end. Every
point-charge integral in Planck takes this path: \(V_{ne}\), the PCM
reaction field and the electrostatic potential.

### Cavity Construction (SWIG)

A cavity whose tesserae appear and vanish as atoms move gives an energy with
jumps, and its gradient does not exist at those geometries. Planck therefore
uses the switching/Gaussian (SWIG) discretization of Lange and Herbert
(J. Chem. Phys. 133, 244111 (2010)), which is also PySCF's default C-PCM
cavity. Every tessera property is a smooth function of the nuclear
coordinates.

Each atom \(J\) is wrapped in a sphere of radius

\[
R_J = s \cdot R_J^{\text{vdW}},
\]

where \(R_J^{\text{vdW}}\) is the modified Bondi radius (the table in
`src/lookup/elements.cpp`, with H at 1.1 Å instead of 1.2 Å) and \(s\) is
`cavity_scale` (default 1.2). Each sphere is sampled by an \(N\)-point Lebedev
grid (`surface_points_per_atom`, default 302) with weights \(w_i\) that sum
to \(4\pi\).

**Switching.** Instead of a buried/exposed test, a point \(i\) on atom
\(A\)'s sphere is faded out as it enters other spheres:

\[
F_i = \prod_{J \ne A} h\!\left(\frac{r_{iJ} - R_{\text{in},J}}{R_{\text{sw},J}}\right),
\qquad
h(x) = x^3(10 - 15x + 6x^2) \text{ on } [0, 1],
\]

with \(h = 0\) below 0 and \(h = 1\) above 1. Here
\(R_{\text{sw}} = R\sqrt{14/N}\),
\(\alpha = \tfrac12 + R/R_{\text{sw}} - \sqrt{(R/R_{\text{sw}})^2 - 1/28}\) and
\(R_{\text{in}} = R - \alpha R_{\text{sw}}\). The tessera area is
\(a_i = w_i R_A^2 F_i\). Points with \(w_i F_i \le 10^{-16}\) are dropped;
their weight has already faded to zero, so dropping them changes nothing.

**Gaussian charges.** Each tessera carries a normalized Gaussian charge of
width

\[
\xi_i = \frac{\zeta_N}{R_A \sqrt{w_i}},
\]

where \(\zeta_N\) is the York-Karplus constant for the \(N\)-point Lebedev
grid (`SWIG_ZETA` in `pcm.cpp`). Lebedev sizes with no published constant
(74, 230, 266) are rejected.

The cavity is built once per geometry: once for a single point, and again at
every step of a geometry optimization and every displacement of a frequency
calculation (see below).

### The Surface Influence Matrix \(\mathbf{D}\)

Two Gaussian charges interact through
\(\operatorname{erf}(\xi_{ij} r_{ij})/r_{ij}\), with
\(\xi_{ij} = \xi_i\xi_j/\sqrt{\xi_i^2 + \xi_j^2}\). This is finite at every
separation, so

\[
D_{ij} = \frac{\operatorname{erf}(\xi_{ij}\,|\mathbf{s}_i - \mathbf{s}_j|)}{|\mathbf{s}_i - \mathbf{s}_j|},
\qquad
D_{ii} = \frac{\xi_i\sqrt{2/\pi}}{F_i}.
\]

The diagonal is a Gaussian's self-energy divided by its switching value. As a
tessera fades (\(F_i \to 0\)) its self-energy diverges, so its charge goes
smoothly to zero. This is what makes the energy continuous as points cross
sphere boundaries. The old scheme's empirical disc self-energy
(\(1.07\sqrt{4\pi/a_i}\)) is gone. \(\mathbf{D}\) is dense, symmetric and
positive-definite, and is solved by LDLT.

### Total Solute Potential at the Surface

The right-hand side of the C-PCM linear system is the total electrostatic
potential the solute produces at each tessera. It splits into a nuclear and
an electronic piece:

\[
\phi^{\text{tot}}(\mathbf{s}_i) = \underbrace{\sum_A Z_A\,\frac{\operatorname{erf}(\xi_i|\mathbf{s}_i - \mathbf{R}_A|)}{|\mathbf{s}_i - \mathbf{R}_A|}}_{\phi^{\text{nuc}}_i}
+ \sum_{\mu\nu} P_{\mu\nu}\,\Bigl[\!\!\!\!
\underbrace{- \int \chi_\mu^*(\mathbf{r})\,\chi_\nu(\mathbf{r})\,\frac{\operatorname{erf}(\xi_i|\mathbf{r} - \mathbf{s}_i|)}{|\mathbf{r} - \mathbf{s}_i|}\,\mathrm{d}\mathbf{r}}_{V^{(i)}_{\mu\nu}}
\Bigr],
\]

where one may choose a sign convention that folds the electron sign into the
integral matrix \(\mathbf{V}^{(i)}\). The matrices \(\mathbf{V}^{(i)}\) are
*independent of the density*: each is the AO matrix of a unit Gaussian charge
at \(\mathbf{s}_i\). Planck does **not** store them. Storing them costs
\(N_{\text{tess}} N_{\text{basis}}^2\) doubles: 471 MB for naphthalene/6-31G*
(2138 tesserae, 166 functions), and gigabytes for larger molecules. Instead,
every SCF iteration contracts the density on the fly in one sweep over the
shell pairs, parallel over tesserae:

\[
\phi^{\text{el}}_i = \sum_{\mu\nu} P_{\mu\nu}\,V^{(i)}_{\mu\nu}.
\]

This is `_compute_electronic_potential` with a Gaussian exponent per point.
The nuclear potential \(\phi^{\text{nuc}}_i\) and the factor of
\(\mathbf{D}\) depend only on the geometry and are built once.

### Apparent Charges and the Reaction-Field Operator

With the precomputed pieces in hand, each SCF iteration does:

1. **Total potential at the surface:**
   \(\phi^{\text{tot}}_i = \phi^{\text{nuc}}_i + \sum_{\mu\nu} P_{\mu\nu}\,V^{(i)}_{\mu\nu}\).
2. **Solve C-PCM linear system:**
   \(\mathbf{D}\,\mathbf{q} = -f(\varepsilon)\,\boldsymbol{\phi}^{\text{tot}}\)
   by back-substitution with the LDLT factor stored in `PCMState`.
3. **Reaction-field operator in AO basis:**
   \(V^{\text{rxn}}_{\mu\nu} = \sum_i q_i \, V^{(i)}_{\mu\nu}\)
   — one nuclear-attraction-like build with all tessera charges at once
   (`_compute_external_charge_attraction`).
4. **Solvation energy contribution:**
   \(G^{\text{rxn}} = \tfrac{1}{2}\,\mathbf{q}^\top \boldsymbol{\phi}^{\text{tot}}\).

Because both \(\mathbf{q}\) and \(\boldsymbol{\phi}^{\text{tot}}\) depend on
\(\mathbf{P}\), \(V^{\text{rxn}}_{\mu\nu}\) depends on the density, and the
problem is genuinely self-consistent — the reaction field must be rebuilt at
every SCF iteration alongside the Coulomb and exchange terms.

### Coupling to the SCF / KS-DFT Loop

For RHF the working Fock matrix becomes

\[
\mathbf{F} = \mathbf{F}^{\text{gas}} + \mathbf{V}^{\text{rxn}},
\]

and the reported electronic energy at each iteration is

\[
E^{\text{elec}} = E^{\text{gas}}_{\text{elec}} + G^{\text{rxn}},
\]

where \(E^{\text{gas}}_{\text{elec}}\) is the standard
\(\tfrac{1}{2}\mathrm{tr}[\mathbf{P}(\mathbf{H}^{\text{core}} + \mathbf{F}^{\text{gas}})]\)
formed *before* PCM is added.

For UHF the same reaction-field operator is added to *both* spin Fock matrices,

\[
\mathbf{F}_\alpha = \mathbf{F}_\alpha^{\text{gas}} + \mathbf{V}^{\text{rxn}}, \qquad
\mathbf{F}_\beta  = \mathbf{F}_\beta^{\text{gas}}  + \mathbf{V}^{\text{rxn}},
\]

because \(V^{\text{rxn}}\) is built from the *total* density
\(\mathbf{P} = \mathbf{P}_\alpha + \mathbf{P}_\beta\) and is spin-independent.
The same pattern is used in KS-DFT: RKS adds \(\mathbf{V}^{\text{rxn}}\) to
the single Fock matrix; UKS adds the same
operator to both spin channels. In every case the solvation energy
\(G^{\text{rxn}}\) is added to the electronic part of the total energy *once*,
not twice — the \(\tfrac{1}{2}\) prefactor in \(G^{\text{rxn}}\) is exactly the
factor that prevents double counting when the reaction-field operator is also
inside \(\mathbf{F}\).

Many program outputs also report the converged solvation energy separately so
the user can see the dielectric stabilization distinct from the gas-phase
total.

### Spherical Basis

The point-charge integrals, like every integral in Planck, are evaluated in
the Cartesian basis. In a spherical run the SCF density lives in the
spherical working basis, so `evaluate_pcm_reaction_field` converts it once
on entry (\(\mathbf{P}_{\text{cart}} = \mathbf{C}^\top \mathbf{P}_{\text{sph}} \mathbf{C}\),
`BasisFunctions::to_cartesian`) before the \(\phi^{\text{el}}\) sweep. It
returns \(\mathbf{V}^{\text{rxn}}\) in the working basis
(\(\mathbf{C}\,\mathbf{V}_{\text{cart}}\,\mathbf{C}^\top\), `to_working`). Every
caller already passes and expects working-basis matrices, so nothing else
changes; in a Cartesian run both conversions are the identity. The gradient
term below converts the density the same way.

### The Analytic Gradient

**Why no response term is needed.** Write the solvation energy in terms of
the potential alone. With \(\mathbf{q} = -f\,\mathbf{D}^{-1}\boldsymbol{\phi}\),

\[
G^{\text{rxn}} = \tfrac12\,\mathbf{q}^\top\boldsymbol{\phi}
= -\tfrac{f}{2}\,\boldsymbol{\phi}^\top \mathbf{D}^{-1} \boldsymbol{\phi}.
\]

The SCF with PCM minimizes the total energy, \(G^{\text{rxn}}\) included,
with respect to the orbitals, and \(\mathbf{q}\) is a function of the density.
So the energy is stationary in every wavefunction parameter, and its nuclear
gradient needs only the *explicit* geometry dependence at fixed density, as
for a plain SCF. No CPHF or Z-vector solve is involved. Differentiating at
fixed \(\mathbf{P}\):

\[
\frac{\partial G^{\text{rxn}}}{\partial R}
= -f\,\boldsymbol{\phi}^\top \mathbf{D}^{-1}\frac{\partial\boldsymbol{\phi}}{\partial R}
+ \frac{f}{2}\,\boldsymbol{\phi}^\top \mathbf{D}^{-1}\frac{\partial\mathbf{D}}{\partial R}\mathbf{D}^{-1}\boldsymbol{\phi}
= \mathbf{q}^\top\frac{\partial\boldsymbol{\phi}}{\partial R}
+ \frac{1}{2f}\,\mathbf{q}^\top\frac{\partial\mathbf{D}}{\partial R}\,\mathbf{q}.
\]

Splitting \(\boldsymbol{\phi} = \boldsymbol{\phi}^{\text{nuc}} + \boldsymbol{\phi}^{\text{el}}\)
gives the three terms PySCF also uses (`solvent/grad/pcm.py`). Planck has
one function for each:

| Term | Expression | Function |
|---|---|---|
| `grad_nuc` | \(\mathbf{q}^\top\,\partial\boldsymbol{\phi}^{\text{nuc}}/\partial R\) | `Solvation::pcm_grad_nuc` |
| `grad_qv` | \(\mathbf{q}^\top\,\partial\boldsymbol{\phi}^{\text{el}}/\partial R\) at fixed \(\mathbf{P}\) | `Solvation::pcm_grad_qv` |
| `grad_solver` | \(\mathbf{q}^\top(\partial\mathbf{D}/\partial R)\,\mathbf{q}/(2f)\) | `Solvation::pcm_grad_solver` |

`Gradient::pcm_gradient` re-solves \(\mathbf{q}\) at the converged density
with one `evaluate_pcm_reaction_field` call and returns the sum. The HF
driver and the KS gradient each add it once.

**How the geometry enters.** A tessera lives on its owning atom's sphere,
\(\mathbf{s}_i = \mathbf{R}_A + R_A\mathbf{u}_i\), so it moves rigidly with
atom \(A\): \(\partial\mathbf{s}_i/\partial\mathbf{R}_A = \mathbf{I}\). The
widths \(\xi_i\) depend only on the Lebedev weights and the radii, so they
do not move. Under C-PCM the areas do not enter at all. Every distance-dependent
piece goes through the radial derivative of the Gaussian-charge kernel,

\[
\frac{\mathrm{d}}{\mathrm{d}r}\,\frac{\operatorname{erf}(\xi r)}{r}
= \frac{2\xi}{\sqrt{\pi}}\,\frac{e^{-\xi^2 r^2}}{r} - \frac{\operatorname{erf}(\xi r)}{r^2}.
\]

**`grad_nuc`.** Each pair (tessera \(i\), nucleus \(J\)) contributes
\(q_i Z_J k'(r)\,\hat{\mathbf{r}}\) with \(\mathbf{r} = \mathbf{s}_i - \mathbf{R}_J\),
added to the owning atom \(A\) and subtracted from \(J\). The \(J = A\) term
cancels exactly, because that distance is the sphere radius, so it is skipped.

**`grad_solver`.** Off the diagonal, \(D_{ij}\) depends on
\(\mathbf{s}_i - \mathbf{s}_j\) through the same kernel with
\(\xi_{ij}\). Pairs on the same sphere are rigid and skipped. The diagonal is
the part a hard cavity would not have:
\(D_{ii} = \xi_i\sqrt{2/\pi}/F_i\), so

\[
\frac{\partial D_{ii}}{\partial R} = -\frac{D_{ii}}{F_i}\frac{\partial F_i}{\partial R}
= -D_{ii}\sum_{J\ne A}\frac{h'(x_{iJ})}{h(x_{iJ})}\,\frac{\partial x_{iJ}}{\partial R},
\qquad
h'(x) = 30x^2(1-x)^2,
\]

where \(x_{iJ} = (|\mathbf{s}_i - \mathbf{R}_J| - R_{\text{in},J})/R_{\text{sw},J}\)
moves with both \(A\) and \(J\). The division by \(h\) is safe: a tessera
that survived pruning has \(h > 0\) for every \(J\). `build_pcm_state` keeps
\(R_{\text{in}}\) and \(R_{\text{sw}}\) per atom for this.

**`grad_qv`.** The electronic potential at tessera \(i\) is
\(\phi^{\text{el}}_i = -\mathbf{P} : \mathbf{V}^{(i)}\), and
\(V^{(i)}_{\mu\nu}\) depends on three centres: the two basis-function
centres \(\mathbf{A}\), \(\mathbf{B}\) and the charge centre
\(\mathbf{C} = \mathbf{s}_i\). Two facts make it cheap:

- The derivative of a Cartesian Gaussian with respect to its centre is two
  Gaussians with shifted angular momentum:
  \(\partial_{A_x}\,\chi_{\mathbf{a}} = 2\alpha\,\chi_{\mathbf{a}+1_x} - a_x\,\chi_{\mathbf{a}-1_x}\),
  and the same for \(\mathbf{B}\) with \(\beta\).
- The integral depends only on relative positions, so
  \(\partial_{\mathbf{C}} = -(\partial_{\mathbf{A}} + \partial_{\mathbf{B}})\).
  No separate charge-centre recurrence is needed.

`ObaraSaika::_compute_electronic_potential_gradient` therefore runs the same
shell-block vertical recurrence as the energy, one angular-momentum level
higher (to \(L_A + L_B + 1\)). It accumulates three slices per primitive
pair, weighted by \(w\), \(2\alpha w\) and \(2\beta w\). They cannot share
one slice, because \(\alpha\) and \(\beta\) differ between primitives. The
horizontal recurrence then reads the shifted components. Tesserae are
grouped by owning atom, so the charge-centre term lands on that atom once
per (shell pair, atom), and the per-block results are summed in a fixed
order, which keeps the gradient independent of the thread count.

**Validation, and two lessons from it.** Each term was checked against a
finite difference before the terms were summed. The finite difference of
`grad_solver` taught two things:

- *Use physical charges.* Random charges of size \(10^{-2}\) put a large
  \(q_i\) on tesserae that have nearly faded out (\(F_i \sim 10^{-16}\), so
  \(D_{ii} \sim 10^{16}\)), where a real solve gives \(q_i \sim F_i\). The
  term \(q_i^2 D_{ii}\) then dominates and the finite difference means
  nothing. The test uses \(\mathbf{q} = -f\mathbf{D}^{-1}\boldsymbol{\phi}^{\text{nuc}}\).
- *The switching function limits the step.* \(h\) is only \(C^2\) at
  \(x = 0\) and \(x = 1\), so a stencil that straddles either end is poor.
  The error fell from \(3\times10^{-4}\) at a step of \(10^{-3}\) Bohr to
  \(10^{-9}\) at \(10^{-4}\), converging on the analytic value.

Against PySCF 2.13.0 each term matches its namesake (`grad_nuc`, `grad_qv`,
`grad_solver`) to all ten printed digits on C1 H₂O₂/6-31G*. The total
matches to every printed digit (DFT to \(1.6\times10^{-11}\) Ha/Bohr), and
a five-point finite difference of the SCF energy agrees to
\(4.2\times10^{-8}\) Ha/Bohr. That last check is the end-to-end proof that
no response term was missed. The PCM terms are cheap: 0.46 s of a 33 s
anthracene/6-31G* gradient run.

### Geometry Optimization and Frequencies

With the gradient in place, optimization and frequencies need no new
derivatives, only the right cavity at every geometry. This is easy to get
silently wrong: a loop that rebuilds the basis but reuses, or omits, the
cavity still converges, just to the wrong answer. Three loops each build
their own cavity with `build_pcm_state`, pass it to the SCF and add
`pcm_gradient`:

- the geometry-optimization step (`src/opt/geomopt.cpp`), which is also
  reused for every displaced geometry of the semi-numerical Hessian via
  `HartreeFock::Opt::run_scf_gradient` (`src/freq/hessian.cpp`);
- the final symmetry SCF after an optimization (`src/hf_driver.cpp`), which
  reorients the molecule. Without the cavity there, a PCM optimization of
  water ended on the gas-phase energy, 0.0115 Eh above the solvated one.

`build_pcm_state` returns a disabled state when no solvent is requested, so
the gas-phase path is unchanged. `planck-dft` already rebuilt the cavity in
`prepare_current_geometry`. Against PySCF's `geometric_solver` and its
analytic PCM Hessian, water/6-31G* reaches the same optimum (RHF
\(1.3\times10^{-9}\) Eh, RKS PBE to every printed digit) and the RHF
frequencies agree within 0.31 cm⁻¹.

### Input Format and Solvent Library

PCM is requested with a `%begin_pcm` block. A representative input
(`tests/inputs/regression/hf/water_rhf_pcm_swig_631gd.hfinp`) reads:

```
%begin_pcm
    model                   pcm
    solvent                 water
    cavity_scale            1.2
    surface_points_per_atom 302
%end_pcm
```

Recognized keywords (parsed by `_parse_pcm` in `src/io/io.cpp`):

| Keyword | Meaning |
|---|---|
| `model` | `pcm` / `cpcm` (alias for the same C-PCM model) or `none` |
| `solvent` | Named solvent; sets dielectric from a small built-in table |
| `dielectric` / `epsilon` / `eps` | Override the dielectric directly |
| `cavity_scale` | van der Waals radius scale \(s\) (default 1.2) |
| `surface_points` / `surface_points_per_atom` | Lebedev points per atomic sphere before SWIG pruning (default 302; must be a Lebedev size with a SWIG constant) |

Built-in solvent dielectrics (`dielectric_from_solvent_name` in `io.cpp`):
water (78.3553), acetonitrile (35.688), methanol (32.613), ethanol (24.852),
DMSO (46.826), dichloromethane (8.93), chloroform (4.7113), THF (7.4257),
toluene (2.3741), benzene (2.2706), hexane (1.8819). Lines in `%begin_pcm`
are processed sequentially and both `solvent` and `dielectric`/`epsilon`/`eps`
write directly to `solvation._dielectric`, so whichever keyword appears **last**
wins.

PCM works with `calculation energy`, `gradient`, `geomopt`, `frequency` and
`geomoptfreq`. Numeric bounds are checked in `src/io/io.cpp`
(`validate_pcm_values`), while workflow and method gating lives in
`SCF::validate_request_support` (`src/scf/capabilities.cpp`) and
`DFT::Driver::validate_functional_support` (`src/dft/capabilities.cpp`), which
reject combinations not implemented with PCM: imaginary-mode following,
transition-state search and IRC (`tsopt`/`irc`/`tsirc`), post-HF correlation,
ROHF references, TDDFT, stability analysis, polarizability/Raman, RI-JK
gradients, and analytic Hessians (falling back to semi-numerical under
`hessian auto`).

### Limitations and Cost

- **SCF/KS level only.** Post-HF (MP2, CC, CASSCF), TDDFT, ROHF and the
  double-hybrid gradients are not coupled to PCM. Imaginary-mode following
  is rejected under PCM.
- **C-PCM only.** The dielectric scaling is \((\varepsilon - 1)/\varepsilon\).
  IEF-PCM, SS(V)PE and COSMO's \(\varepsilon + \tfrac12\) form are not
  implemented.
- **Orientation dependence.** The Lebedev grid is fixed to the lab axes, so
  the energy changes slightly under rigid rotation. A denser grid reduces the
  change but does not remove it; PySCF behaves the same way.
- **Cost.** Setup builds \(\mathbf{D}\) and factors it once
  (\(O(N_{\text{tess}}^3)\)). Each SCF iteration adds two integral sweeps,
  each \(O(N_{\text{tess}} \times \text{shell-pair primitives})\), plus an
  \(O(N_{\text{tess}}^2)\) back-substitution. Memory is the
  \(N_{\text{tess}}^2\) factor. With direct SCF, naphthalene/6-31G* RHF
  with PCM (2160 tesserae) takes 13.7–13.9 s and 0.13 GB; the two sweeps
  cost about 0.3 s per iteration. The earlier design stored one AO matrix
  per tessera and took 13.5–13.7 s and 0.63 GB: it paid for the matrices
  once and then did only a Frobenius product per tessera each iteration.
  The per-shell-pair kernel is what brought the sweeps level with it (they
  took about 1.05 s per iteration with a per-component kernel).
  `docs/PCM_GEOMETRY.md` has the measurements.

### Code Map

| Concept | File | Function |
|---|---|---|
| `OptionsSolvation` (model, dielectric, scale, npoints) | `src/base/types.h` | `OptionsSolvation` |
| `SolvationModel::{None, PCM}` | `src/base/types.h` | enum |
| `%begin_pcm` parser + solvent table | `src/io/io.cpp` | `_parse_pcm`, `dielectric_from_solvent_name` |
| SWIG cavity, influence-matrix factor, nuclear potential | `src/solvation/pcm.cpp` | `build_pcm_state`, `switch_h`, `SWIG_ZETA` |
| Fused electronic potential at the tesserae | `src/integrals/os.cpp` | `_compute_electronic_potential` (`exponents`) |
| Shell-block point-charge integrals (Gaussian or point) | `src/integrals/os.cpp` | `nuclear_shell_blocks`, `nuclear_vrr_accumulate`, `nuclear_block_from_slice` |
| SCF reaction field per iteration | `src/solvation/pcm.cpp` | `evaluate_pcm_reaction_field` |
| RHF + PCM coupling | `src/scf/scf.cpp` | `run_rhf` (`evaluate_pcm_reaction_field`) |
| UHF + PCM coupling | `src/scf/scf.cpp` | `run_uhf` (`evaluate_pcm_reaction_field`) |
| RKS / UKS + PCM coupling | `src/dft/ks_scf.cpp` | KS Fock assembly with `pcm_potential` |
| Spherical-basis conversion | `src/solvation/pcm.cpp` | `evaluate_pcm_reaction_field` (`to_cartesian`, `to_working`) |
| Influence matrix (for the gradient test too) | `src/solvation/pcm.cpp` | `pcm_influence_matrix` |
| Cavity gradient terms | `src/solvation/pcm.cpp` | `pcm_grad_nuc`, `pcm_grad_solver` (`switch_dh`, `erf_kernel_dr`) |
| Integral gradient term | `src/integrals/os.cpp`, `src/solvation/pcm.cpp` | `_compute_electronic_potential_gradient`, `pcm_grad_qv` |
| PCM term of every SCF/KS gradient | `src/gradient/gradient.cpp` | `Gradient::pcm_gradient` |
| Cavity rebuilt per geometry | `src/opt/geomopt.cpp`, `src/hf_driver.cpp` | `build_pcm_state` (`src/freq/hessian.cpp` delegates via `Opt::run_scf_gradient`) |
| Workflow gating | `src/scf/capabilities.cpp`, `src/dft/capabilities.cpp`, `src/io/io.cpp` | `validate_request_support`, `validate_functional_support`, `validate_pcm_values` |

---

## 24. Basis Set Superposition Error and the Counterpoise Correction

When you compute the interaction energy of a dimer \(A\cdots B\) as

\[
\Delta E_{\text{raw}} = E_{AB} - E_A - E_B,
\]

the answer is contaminated by an artifact called **basis set superposition
error (BSSE)**. In the dimer calculation, the basis functions centered on
\(B\) are available to help describe the electrons of \(A\) (and vice versa).
In the isolated-monomer calculations, each monomer has only its own basis
functions. The dimer is therefore described in a *larger* effective basis than
the sum of the monomers, so \(E_{AB}\) is artificially lowered relative to
\(E_A + E_B\). The result is a spurious *over*-binding that vanishes only at the
complete-basis-set limit. With small bases it can be large — for the water
dimer in STO-3G it is roughly half of the total interaction energy.

### Ghost atoms

The fix, due to Boys and Bernardi, is the **counterpoise (CP) correction**.
The idea: recompute each monomer *in the full dimer basis*, so it too enjoys
the extra basis functions, and subtract that lowering out. The device that
makes this possible is the **ghost atom** — a center that carries basis
functions but no nuclear charge and no electrons.

A ghost atom keeps its element identity, so the appropriate basis shells are
placed at its position, but it contributes **zero** to every physical quantity
of the wavefunction:

- it adds **no electrons** (the electron count is \(\sum_A Z_A - q\) summed over
  *real* nuclei only),
- it adds **no nuclear repulsion**, since \(Z_{\text{ghost}} = 0\) makes every
  \(Z_A Z_{\text{ghost}} / R\) term vanish,
- it adds **no electron-nucleus attraction**, since the \(-Z_{\text{ghost}}/r\)
  term it would place in \(\mathbf V_{ne}\) is zero.

What the ghost *does* contribute is its basis functions: they enlarge the AO
space, enter the overlap \(\mathbf S\), the kinetic matrix \(\mathbf T\), and
the two-electron integrals exactly as ordinary functions, and so they are
available to the real electrons. A single helium atom placed in the AO basis of
an absent partner 3 Å away is still a 2-electron RHF problem, but it variationally
exploits the extra functions and lands slightly below isolated helium in its own
basis — that lowering *is* the basis-set extension energy that BSSE is made of.

A practical note: a ghost breaks whatever point-group symmetry the *real* nuclei
possess (a ghost at one site of an otherwise-symmetric dimer is not equivalent
to the real atom it shadows), so symmetry-adapted machinery must be disabled
whenever ghosts are present. Both binaries do this. A ghost keeps its element's
atomic number, so the symmetry detector would otherwise treat it as a nucleus.
`planck-dft` once found D\(_{\infty h}\) for a helium atom with a ghost
partner, and the SCF failed to converge.

### Ghost atoms on a DFT grid

Kohn-Sham DFT adds one decision that Hartree-Fock never faces: a ghost needs
grid points. Its basis functions carry density, and the XC energy is a
quadrature over the molecular grid, so the region around a ghost must be
integrated like any other. How should the ghost's own atomic grid be built?

Planck builds it with the element's atomic number, exactly as for the real
atom: the same radial count, Treutler \(\xi\), angular pruning and Becke
radius. There are two reasons:

- **The basis functions are the element's.** A ghost oxygen carries tight
  oxygen functions, and a grid sized for \(Z = 0\) (hydrogen-like) would
  integrate them poorly.
- **Grid error cancels in the counterpoise difference.** With the element's
  grid, the dimer and the ghosted-monomer runs use the *same* grid. Whatever
  error the grid carries then cancels in \(E_A^{*} - E_A\).

PySCF reached the same choice independently. Before version 2.14 it built a
ghost's grid as if \(Z = 0\), which PR #3302 fixed as a bug, checked against
Q-Chem. On a water dimer with one ghosted monomer (PBE/6-31G\*) the two
treatments differ by \(3\times10^{-8}\) Eh. Planck's three ghost gates (RKS
PBE, RKS B3LYP, UKS PBE) are tight enough to tell them apart.

### The five counterpoise energies

For a dimer with fragments \(A\) and \(B\), the CP procedure runs five SCF
calculations:

| Calculation | Geometry | Basis | System |
|-------------|----------|-------|--------|
| \(E_{AB}\)   | dimer | dimer basis | full dimer |
| \(E_A\)      | \(A\) in place | \(A\)'s basis only | monomer \(A\) |
| \(E_B\)      | \(B\) in place | \(B\)'s basis only | monomer \(B\) |
| \(E_A^{*}\)  | \(A\) in place | dimer basis (\(B\) ghosted) | monomer \(A\) |
| \(E_B^{*}\)  | \(B\) in place | dimer basis (\(A\) ghosted) | monomer \(B\) |

For the *free* monomers the partner atoms are absent entirely (true monomer
basis); for the *starred* monomers the partner atoms are present as ghosts (full
dimer basis). All geometries are frozen at the dimer geometry — CP corrects the
basis, not the structure.

The derived quantities are

\[
\text{BSSE} = (E_A^{*} - E_A) + (E_B^{*} - E_B) \le 0,
\]
\[
\Delta E_{\text{raw}} = E_{AB} - E_A - E_B, \qquad
\Delta E_{\text{CP}} = E_{AB} - E_A^{*} - E_B^{*} = \Delta E_{\text{raw}} - \text{BSSE}.
\]

Each starred monomer is *lower* than its free counterpart — more basis functions
can only lower a variational energy — so the BSSE is always non-positive and the
CP correction always makes the interaction *less* binding.

### Two worked examples

**He\(_2\) / cc-pVDZ at 3 Å.** The five energies (Hartree) are

\[
\begin{aligned}
E_{AB} &= -5.71032009, & E_A = E_B &= -2.85516048, \\
E_A^{*} = E_B^{*} &= -2.85517107.
\end{aligned}
\]

Then \(\text{BSSE} = 2(E_A^{*}-E_A) = -2.1\times10^{-5}\) Eh \(= -0.013\)
kcal/mol, \(\Delta E_{\text{raw}} = +0.0005\) kcal/mol, and
\(\Delta E_{\text{CP}} = \Delta E_{\text{raw}} - \text{BSSE} = +0.014\) kcal/mol.
Hartree-Fock has no dispersion, so He\(_2\) is genuinely unbound. The raw number
shows a spurious whisper of binding; removing the BSSE restores the correct
sign — a small repulsion. This is the diagnostic value of CP: it tells you how
much of an apparent interaction is real and how much is the basis cheating.

**Water dimer / STO-3G.** Here the raw interaction is \(-5.53\) kcal/mol, the
BSSE is \(-4.13\) kcal/mol, and the CP-corrected interaction is \(-1.40\)
kcal/mol. With a minimal basis the superposition error is roughly *half* of the
apparent binding — a vivid warning that small-basis interaction energies are not
to be trusted uncorrected.

**Water dimer / B3LYP / cc-pVDZ (spherical).** Even a polarized double-zeta
basis is far from clean. The raw interaction is \(-8.08\) kcal/mol, the BSSE
\(-3.56\) kcal/mol, and the CP-corrected interaction \(-4.52\) kcal/mol.
Almost all of the BSSE sits on the acceptor monomer. Adding D3(BJ) dispersion
changes the interaction energies but leaves the BSSE identical to every digit:
the dispersion term counts only real atoms, so ghosts add nothing to it, which
is the counterpoise-consistent choice.

### One driver for every method

The five-calculation recipe never asks *how* an energy is computed. Planck's
`run_counterpoise` (`src/bsse/counterpoise.cpp`) therefore takes the
single-point calculation as a parameter:

- `hartree-fock` passes its whole single point: the phases from the basis to
  the converged SCF (`converge_reference`, the same function `Driver::run`
  calls) and then the requested post-HF method (`run_post_hf`). MP2, coupled
  cluster and FCI counterpoise, Cartesian or spherical, come with it;
- `planck-dft` passes its Kohn-Sham single point, double hybrids included, so
  DFT counterpoise is the same driver, not a copy.

The driver builds each sub-calculation (atom selection, ghosting, fragment
charge and multiplicity) and runs it through whatever function it was given.
Supporting another method means passing another function.

**A lesson in why it is built this way.** The `hartree-fock` sub-calculation
used to be a hand-written copy of the single point that stopped at a Cartesian
SCF. Two defects followed from that copy, and neither raised an error:

- an MP2, CCSD or FCI input printed the *Hartree-Fock* interaction energy;
- a spherical basis with a d shell exited with no message, because the copy
  stored Cartesian overlap and core-Hamiltonian matrices where a spherical SCF
  expects working-basis ones.

Calling the driver's own phases removed both at once, and every later feature
of the single point now reaches counterpoise without further work.

### Correlated counterpoise: what differs between the fragments

Five calculations share one input, so any option that means something
different in the dimer and in a monomer has to be resolved per fragment.
Three such options matter.

- **Frozen core.** `mp2_frozen 2` on the water dimer freezes both oxygen 1s
  orbitals. Copied unchanged into a monomer it would freeze the oxygen 1s *and*
  the lowest valence orbital. So the fragments' counts are given explicitly,
  `frozen 1 1` in `%begin_bsse`: the dimer freezes \(a + b\), which must equal
  `mp2_frozen`, and each monomer freezes only its own. A ghosted monomer
  freezes its own count too, since the ghosts bring functions but no
  electrons, so its lowest occupied orbitals are still its own core. Frozen
  core without the line, counts that do not add up, and orbital lists are
  refused by name.
- **The reference.** A radical fragment makes an RHF input run UHF, which
  RMP2 or RCCSD cannot use. Such a run needs `scf_type uhf` and the
  unrestricted method for all five calculations. On a closed-shell fragment
  UHF from `hcore` simply converges to RHF.
- **The active space.** CASSCF and RASSCF need one active space per
  calculation, and no rule derives a monomer's from the dimer's. They are
  refused, and so is FCIQMC, whose stochastic error bar is larger than a
  typical BSSE.

### The SCF and correlation parts

For a correlated method every energy splits into its SCF part and a
correlation part, and so do the BSSE and the interaction energies. Planck
prints both parts when the method adds a correlation energy (and writes them
to `--json`), because they behave differently with the basis:

- the **SCF part** converges quickly, roughly exponentially in the cardinal
  number \(X\) of a correlation-consistent basis;
- the **correlation part** converges slowly, roughly as \(X^{-3}\), because a
  Gaussian basis describes the electron-electron cusp badly.

A basis-set-limit extrapolation therefore treats the two parts separately, and
it needs them apart.

Frozen-core MP2 on the water dimer in 6-31G\* (Cartesian) shows why:

| / kcal mol\(^{-1}\) | total | SCF part | correlation part |
|---|---|---|---|
| BSSE | \(-1.884\) | \(-0.931\) | \(-0.953\) |
| Interaction, CP-corrected | \(-5.244\) | \(-4.733\) | \(-0.511\) |

The correlation part is a tenth of the interaction energy but *half* of the
BSSE. Correlation needs high angular momentum and diffuse functions, which a
double-zeta basis lacks, so a monomer gains more correlation energy than SCF
energy from its partner's functions. Counterpoise-correcting only the SCF part
would leave most of this error in place.

### Implementation Note: the initial guess and the monomer references

The monomer reference energies \(E_A, E_B\) must be the *true* SCF minima, or the
BSSE is meaningless. Small isolated fragments are exactly where Planck once got
this wrong: a lone helium atom in cc-pVDZ started from SAD stopped
\(5.6\times10^{-6}\) Eh above the true minimum while reporting convergence (see
§6, "Historical Pitfall: Isolated-Atom SAD and the Convergence Test"). That was
a defect in the convergence test, now fixed and gated by `he_sad_ccpvdz`, so SAD
is again safe for monomer references. The general advice still stands: for a
counterpoise study, check the monomer energies against a second guess or a
reference program rather than trusting the iteration count. That is the same
"sanity-check the converged solution, do not trust the loop" lesson as the
broken-symmetry case study in §6.

### Scope and generality

Planck's counterpoise handles a **dimer** (two fragments) with single points
of HF, MP2, coupled cluster and FCI, and of Kohn-Sham DFT including double
hybrids. PCM is refused, because a cavity built around ghost atoms is not
defined. The same construction extends naturally — though with more
bookkeeping — to the site-site (Valiron-Mayer) \(N\)-body counterpoise for
clusters, and to gradients (where the ghost basis functions also contribute
Pulay terms). The ghost-atom primitive itself is
more general than counterpoise: placing ghosts in any single calculation lets you
probe basis-set extension effects, build mixed-basis descriptions, or study how
much a neighbor's functions improve a fragment — all without changing the
physical system.

## 25. Molecular Properties

After SCF convergence Planck can compute several molecular properties from the
converged density matrix. Dipole and quadrupole moments are printed
automatically; population and bond-order reports are printed when
`print_populations true` or the output `verbosity` is `verbose` / `debug`.
This section covers the theory behind each property and the code path that
evaluates it.

### Mulliken Population Analysis

**Theory**

The Mulliken gross population of AO \(\mu\) is

\[
q_\mu = \sum_\nu P_{\mu\nu} S_{\mu\nu}
\]

where \(P\) is the total AO density matrix (for UHF, \(P = P^\alpha + P^\beta\)) and \(S\) is the overlap matrix.  Summing over all AOs centred on atom \(A\) gives the electron population of that atom:

\[
N_A = \sum_{\mu \in A} q_\mu
\]

and the net atomic charge follows by subtracting from the nuclear charge:

\[
Q_A = Z_A - N_A
\]

For an open-shell (UHF) wavefunction, the spin-density matrix \(\Delta P = P^\alpha - P^\beta\) yields the net spin population per atom:

\[
S_A = \sum_{\mu \in A} \sum_\nu \Delta P_{\mu\nu} S_{\mu\nu}
\]

**Code path**

`src/populations/mulliken.cpp` — `mulliken_population_analysis()`

The gross AO population vector is computed as a row-sum of the Hadamard product \(P \circ S\):

```cpp
Eigen::VectorXd gross = (density.array() * overlap.array()).rowwise().sum();
```

The function then iterates over `basis._basis_functions`, accumulates `gross[μ]` into the correct atom bucket via `cv._shell->_atom_index`, and fills an `AtomicPopulation` struct.  When a `spin_density_ptr` is provided the same loop runs a second time over \(\Delta P\).

Population analysis is triggered when `_output._print_populations` is set or `verbosity` is `verbose` / `debug` (see `log_population_report` in `src/hf_report.cpp`).

### Löwdin Population Analysis

**Theory**

Mulliken populations depend directly on the AO overlap partitioning.  Löwdin
analysis instead first orthogonalizes the AO basis with the symmetric overlap
square root:

\[
\mathbf S = \mathbf U\,\mathbf s\,\mathbf U^\mathrm T,
\qquad
\mathbf S^{1/2} = \mathbf U\,\mathbf s^{1/2}\,\mathbf U^\mathrm T
\]

The density matrix is then transformed into the orthogonal Löwdin AO basis:

\[
\widetilde{\mathbf P} = \mathbf S^{1/2}\mathbf P \mathbf S^{1/2}
\]

The AO populations are simply the diagonal elements of this orthogonalized
density,

\[
q_\mu^{\mathrm{L\ddot owdin}} = \widetilde P_{\mu\mu}
\]

and atomic populations are obtained by summing over the AOs on each atom:

\[
N_A^{\mathrm{L\ddot owdin}} = \sum_{\mu \in A} \widetilde P_{\mu\mu}
\]

For open-shell references the same transformation is applied to the spin-density
matrix \(\Delta P = P^\alpha - P^\beta\), giving

\[
\widetilde{\Delta P} = \mathbf S^{1/2}\Delta\mathbf P\,\mathbf S^{1/2}
\]

and the atomic spin population is the sum of the diagonal entries belonging to
that atom.

**Code path**

`src/populations/lodwin.cpp` — `lowdin_population_analysis()`

The implementation diagonalizes the AO overlap with
`Eigen::SelfAdjointEigenSolver`, clips tiny eigenvalues with a numerical
threshold, reconstructs the symmetric square root \(\mathbf S^{1/2}\), and
forms the orthogonalized density and spin-density matrices.  The atomic
accumulation step is then shared with Mulliken analysis through
`accumulate_atomic_populations()`, so the printed report has the same table
layout: per-atom electron population, net charge, and optional spin population.

### Mayer Bond Orders

**Theory**

Mayer bond orders are built from the AO population matrix

\[
\mathbf{PS} = \mathbf P \mathbf S
\]

For atoms \(A\) and \(B\), the closed-shell Mayer bond order is

\[
B_{AB}^{\mathrm{Mayer}} =
\sum_{\mu \in A}\sum_{\nu \in B}
(\mathbf{PS})_{\mu\nu}(\mathbf{PS})_{\nu\mu}
\]

This measures how strongly the AO subspaces on atoms \(A\) and \(B\) mix
through the occupied density in a non-orthogonal basis.

For open-shell references Planck uses the spin-resolved form, summing separate
\(\alpha\) and \(\beta\) contributions with a leading factor of 2:

\[
B_{AB}^{\mathrm{Mayer}} =
2\sum_{\mu \in A}\sum_{\nu \in B}
\left[
(\mathbf P^\alpha \mathbf S)_{\mu\nu}(\mathbf P^\alpha \mathbf S)_{\nu\mu}
+
(\mathbf P^\beta \mathbf S)_{\mu\nu}(\mathbf P^\beta \mathbf S)_{\nu\mu}
\right]
\]

The factor of 2 is what makes the spin-resolved form reduce to the closed-shell
expression above: \(\mathbf P\) there is the *total* density \(\mathbf P =
2\,\mathbf C_{\mathrm{occ}}\mathbf C_{\mathrm{occ}}^\top\), so for a closed shell
\(\mathbf P^\alpha = \mathbf P^\beta = \mathbf P/2\) and
\(2[2\,(\tfrac12\mathbf P\mathbf S)^2] = (\mathbf P\mathbf S)^2\). Dropping the
2 halves every open-shell bond order (e.g. H–H would print \(\approx 0.5\)
instead of 1); this was a real bug, fixed and PySCF-anchored (H₂ RHF
\(B(\mathrm{H\text{-}H})=1\), H₂O⁺ UHF \(B(\mathrm{O\text{-}H})=0.760\)).

The diagonal \(B_{AA}\) is left at zero in the printed matrix, and the
off-diagonal matrix is symmetrized.

**Code path**

`src/populations/bond-order.cpp` — `mayer_bond_order_analysis()`

The routine first validates the density dimensions and builds the AO lists for
each atom.  It then forms either \(\mathbf P\mathbf S\) or the spin-resolved
\(\mathbf P^\alpha\mathbf S\) / \(\mathbf P^\beta\mathbf S\) products and loops
over atom pairs \(A < B\).  For each AO pair \(\mu \in A\), \(\nu \in B\) it
accumulates the appropriate product into a dense `natoms × natoms` bond-order
matrix.  `src/hf_report.cpp` prints the final matrix below the Mulliken and
Löwdin tables whenever population reporting is enabled.

### ESP-Derived Charges (CHELPG and RESP)

**Theory**

Mulliken and Löwdin charges partition the density by *which basis function owns
it*, which is a bookkeeping choice rather than an observable — a Löwdin charge
can move by tenths of an electron between STO-3G and cc-pVTZ on the same
geometry. ESP-derived charges instead ask a physical question: what set of point
charges on the nuclei best reproduces the potential the molecule actually
presents to its surroundings?

The molecular electrostatic potential at a point \(\mathbf r\) is

\[
\phi(\mathbf r) =
\sum_A \frac{Z_A}{|\mathbf r - \mathbf R_A|}
-
\sum_{\mu\nu} P_{\mu\nu}
\left\langle \mu \left| \frac{1}{|\mathbf r - \mathbf r'|} \right| \nu \right\rangle
\]

The second term is the same one-electron potential integral the nuclear
attraction and C-PCM paths already use. Sampling \(\phi\) at \(m\) points outside
the van der Waals surface and fitting \(n\) atomic charges is then a linear
least-squares problem with design matrix \(A_{ka} = 1/|\mathbf r_k - \mathbf
R_a|\), minimizing \(\|\mathbf{Aq} - \boldsymbol\phi\|^2\) subject to \(\sum_a
q_a = q_{\text{tot}}\).

The constraint enters as a **Lagrange multiplier**, not a penalty:

\[
\begin{pmatrix} 2\mathbf A^\top \mathbf A & \mathbf 1 \\ \mathbf 1^\top & 0 \end{pmatrix}
\begin{pmatrix} \mathbf q \\ \lambda \end{pmatrix}
=
\begin{pmatrix} 2\mathbf A^\top \boldsymbol\phi \\ q_{\text{tot}} \end{pmatrix}
\]

so the total charge is exact rather than approximate. The zero block guarantees a
negative eigenvalue, making the system symmetric **indefinite** — Cholesky would
fail, and the solve uses \(\mathbf{LDL}^\top\).

Atoms buried inside a molecule have little grid nearby and therefore almost no
leverage on \(\phi\), so the unrestrained fit is free to give them large charges
cancelled by their neighbours. Those charges reproduce the ESP but transfer
badly between molecules. **RESP** removes that freedom with a hyperbolic
restraint \(a\sum_a\!\left(\sqrt{q_a^2+b^2}-b\right)\), whose derivative
contributes a *diagonal* \(a/\sqrt{q_a^2+b^2}\) to the normal matrix. Since that
depends on \(\mathbf q\), the same system is simply re-solved until the charges
settle — about seven passes on water — rather than requiring a new solver.

**Grid choice matters, and not for the obvious reason**

CHELPG samples a cubic lattice; Connolly/Merz-Kollman samples nested spheres.
A cubic lattice is not rotationally symmetric, so rotating the molecule changes
*which* points survive the exclusion test. On a field the atom-centred model
cannot represent exactly, the fitted charges then move by 3–7% — and refining
the spacing does not fix it, because a finer lattice is still a lattice.

Spheres dissolve this, but only if sampled correctly. A sphere is rotationally
symmetric; a *fixed discrete sampling* of one is not. Placing the same
Fibonacci point pattern around each atom leaves it pinned to the lab axes, and
the drift stays at 3.3e-02. Planck therefore builds the direction set in a frame
derived from the molecule's own geometry, so it rotates with the molecule by
construction — measured drift 6.9e-15.

**Code path**

`src/populations/esp.cpp`

- `electrostatic_potential()` — assembles \(\phi\) at arbitrary points. The
  electronic term fuses the density contraction into the shell-pair sweep
  (`ObaraSaika::_compute_electronic_potential`) so a 10 000-point grid costs
  \(O(n_{\text{points}}\, n_{\text{pairs}})\) time in \(O(n_{\text{points}})\)
  memory, never materializing one \(n_{\text{basis}}^2\) matrix per point.
- `chelpg_grid()` / `connolly_grid()` — the two samplings, both returning points
  in the `molecule._standard` Bohr frame.
- `fit_esp_charges()` / `fit_resp_charges()` — the constrained solve, with and
  without the restraint. Equivalence groups are additional hard rows in the same
  Lagrange block.

`log_esp_report` in `src/populations/esp.cpp` runs whichever grid was requested, calls
the potential once, and dispatches between the two fits. Both yield the same fit
object, so the printed report is shared.

Triggered by a `%begin_esp` section; there is no verbosity-based fallback,
because generating a grid and fitting charges is real work rather than a
diagnostic print.

### Electric Dipole Moment

**Theory**

The electronic contribution to the electric dipole moment is

\[
\boldsymbol{\mu}^{(e)} = -\sum_{\mu\nu} P_{\mu\nu}\, \langle \mu | \hat{\mathbf{r}} | \nu \rangle
\]

The nuclear contribution is

\[
\boldsymbol{\mu}^{(n)} = \sum_A Z_A \mathbf{R}_A
\]

and the total dipole is \(\boldsymbol{\mu} = \boldsymbol{\mu}^{(e)} + \boldsymbol{\mu}^{(n)}\), reported in Debye (\(1\,\mathrm{a.u.} = 2.5418\,\mathrm{D}\)).

**AO integrals via Obara-Saika moment recurrence**

The one-electron AO integral \(\langle \mu | r_\alpha | \nu \rangle\) is evaluated using a 1-D three-component recurrence `os_1d_moments` in `src/integrals/multipole.cpp`.  For functions centred at \(A\) and \(B\) with angular momenta \(i\) and \(j\) and origin at \(P = (\alpha_a A + \alpha_b B)/(\alpha_a+\alpha_b)\), the recurrence simultaneously computes the overlap \(S_{ij}\), dipole moment \(M^{(1)}_{ij}\), and quadrupole moment \(M^{(2)}_{ij}\) integrals:

\[
M^{(n)}_{i,j} = (P_\alpha - A_\alpha)\,M^{(n)}_{i-1,j} + \frac{j}{2\zeta}\,M^{(n)}_{i-1,j-1} + \frac{i-1}{2\zeta}\,M^{(n)}_{i-2,j} + \frac{n}{2\zeta}\,M^{(n-1)}_{i-1,j}
\]

where \(\zeta = \alpha_a + \alpha_b\) and \(n=0,1,2\) index the overlap, dipole, and quadrupole cases respectively.  The base cases are

\[
M^{(0)}_{0,0} = S_{00} = \sqrt{\frac{\pi}{\zeta}}\,e^{-\alpha_a\alpha_b|A-B|^2/\zeta}, \qquad M^{(n\ge1)}_{0,0} = \frac{n}{2\zeta}\,M^{(n-1)}_{0,0}
\]

The function `_compute_multipole_matrices` in `src/integrals/multipole.cpp` assembles the three \(N_b \times N_b\) dipole matrices (one per Cartesian component \(x,y,z\)) and the six independent upper-triangle elements of the raw quadrupole matrix, parallelised over shell pairs with OpenMP.

### Traceless Quadrupole Moment

**Theory**

The raw second-moment tensor is

\[
\Theta_{\alpha\beta}^{(e)} = -\sum_{\mu\nu} P_{\mu\nu}\, \langle \mu | r_\alpha r_\beta | \nu \rangle, \qquad \Theta_{\alpha\beta}^{(n)} = \sum_A Z_A R_{A,\alpha} R_{A,\beta}
\]

The total raw tensor is \(\Theta = \Theta^{(e)} + \Theta^{(n)}\).  Planck reports the traceless form

\[
Q_{\alpha\beta} = \frac{1}{2}\bigl(3\Theta_{\alpha\beta} - \delta_{\alpha\beta}\,\mathrm{Tr}(\Theta)\bigr)
\]

in atomic units (\(\mathrm{a.u.} = e\,a_0^2\)).  The traceless tensor has five independent components (\(Q_{xx}\), \(Q_{yy}\), \(Q_{xy}\), \(Q_{xz}\), \(Q_{yz}\); \(Q_{zz} = -Q_{xx}-Q_{yy}\)) and transforms as a rank-2 spherical tensor under rotations.

**Code path**

`_compute_multipole_moments` in `src/integrals/multipole.cpp` contracts the six AO quadrupole matrices with the total density matrix to obtain \(\Theta^{(e)}\), then adds the nuclear contribution in a loop over atoms.  The traceless transform is applied element-by-element:

```cpp
const double trace = raw_xx + raw_yy + raw_zz;
Q_xx = 0.5 * (3 * raw_xx - trace);
Q_xy = 1.5 * raw_xy;          // off-diagonal scaled by 3/2
// ... (analogously for all components)
```

Both the dipole and quadrupole moments use the nuclear frame origin \(\mathbf{o} = \mathbf{0}\) (atomic units) as passed by `log_multipole_report` in `src/hf_report.cpp`.

### A Uniform Electric Field

**Theory**

A uniform field \(\mathbf F\) couples to every charge as \(-q\,\mathbf F\cdot\mathbf r\). Electrons carry \(q = -1\) and nuclei \(q = Z_A\), so the Hamiltonian gains

\[
\hat H(\mathbf F) = \hat H(0) + \sum_i \mathbf F\cdot\mathbf r_i - \sum_A Z_A\, \mathbf F\cdot\mathbf R_A = \hat H(0) - \hat{\boldsymbol\mu}\cdot\mathbf F .
\]

The energy then expands as

\[
E(\mathbf F) = E(0) - \boldsymbol\mu\cdot\mathbf F - \tfrac12\, \mathbf F\cdot\boldsymbol\alpha\cdot\mathbf F - \dots,
\qquad
\mu_k = -\frac{\partial E}{\partial F_k},\quad
\alpha_{kl} = -\frac{\partial^2 E}{\partial F_k\,\partial F_l} = \frac{\partial \mu_k}{\partial F_l}.
\]

The first is the dipole of the previous subsection (Hellmann–Feynman: the SCF is variational, so \(\partial E/\partial F_k\) needs no orbital response). The second, the static dipole **polarizability**, does need it; it is the next subsection.

**Code path**

`electric_field Fx Fy Fz` in `%begin_geom` (a.u., input frame) is stored on `Molecule::_electric_field`. The electronic term is the one-electron operator \(\sum_k F_k \langle\mu|r_k|\nu\rangle\), the dipole integrals above; it is added in `_compute_potential` (`src/integrals/base.h`), the one call every H_core build makes (both drivers, the geometry rebuild, counterpoise). The nuclear term \(-\mathbf F\cdot\sum_A Z_A\mathbf R_A\) is a constant added to the nuclear energy in `_compute_nuclear_repulsion`. Two details matter:

- **The origin.** For an ion the dipole depends on the origin, so the field term must use the same one as the printed dipole, the coordinate origin. Otherwise \(-\partial E/\partial F\) and the printed dipole disagree by charge × offset.
- **The guess.** SAD atoms are built from a fresh `Molecule`, so the atomic guess never sees the field. Only the molecular SCF does.

A field breaks the point group and is given in the input frame, so it turns symmetry off. That decision lives in one place, `Molecule::symmetry_blocker()`, which both drivers call (ghost atoms are the other reason; each driver used to carry its own copy of that check). Gradients in a field, `guess full` (which would reuse a checkpoint's H_core built for some other field) and counterpoise are refused by name.

**How it is checked**

`tests/finite_field_dipole_compare.py` runs the input at \(\pm h\) along each axis and compares \(-[E(+h\,\hat e_k) - E(-h\,\hat e_k)]/2h\) with the analytic dipole. At \(h = 10^{-4}\) they agree to \(\le 2.5\times10^{-8}\) a.u. for RHF (spherical), UHF, RKS and UKS. The charged water cation is in the set on purpose: it is the case that would expose a wrong origin. The check is internal, so it cannot see a sign error made consistently in both the field term and the dipole. PySCF closes that hole: the field shifts the UHF water-cation energy by the same amount in both codes, to \(10^{-11}\) Eh.

### Static Polarizability: Coupled-Perturbed HF and KS

**Theory**

Differentiate the SCF in the field. The occupied orbitals mix with the virtuals, \(\mathbf C_o(\mathbf F) = \mathbf C_o + \mathbf C_v \mathbf U + \dots\), and the first-order density for a field along \(l\) is

\[
\mathbf P^{(l)} = \mathbf C_v \mathbf U^{l} \mathbf C_o^{T} + \mathbf C_o \mathbf U^{l\,T} \mathbf C_v^{T} \quad\text{(per spin)}.
\]

Stationarity of the perturbed SCF (the occupied–virtual Fock block stays zero) gives the coupled-perturbed equations

\[
(\epsilon_a - \epsilon_i)\, U^{l}_{ai} + \big[\mathbf G(\mathbf P^{(l)})\big]_{ai} = -(D_l)_{ai},
\qquad\text{i.e.}\qquad
\mathbf A\,\mathbf U^{l} = -(\mathbf D_l)_{vo},
\]

where \(\mathbf D_l\) are the dipole integrals in the MO basis and \(\mathbf G\) is the two-electron response: \(\mathbf J - \tfrac12\mathbf K\) for RHF, \(\mathbf J - \mathbf K^{\sigma}\) per spin for UHF, and for Kohn–Sham the Coulomb term, the scaled exact exchange and the XC kernel \(f_{xc}\) contracted with the trial density. \(\mathbf A\) is the orbital Hessian \(\mathbf A + \mathbf B\) of the stability analysis (Section 6) and SOSCF, applied matrix-free: one Fock build per action. Since \(\mu_k = -\mathrm{tr}(\mathbf P\mathbf D_k) + \dots\),

\[
\alpha_{kl} = -\mathrm{tr}\big(\mathbf D_k \mathbf P^{(l)}\big) = -2\sum_{\sigma}\sum_{ai} (D^{\sigma}_k)_{ai}\, U^{l,\sigma}_{ai}.
\]

A closed shell is the special case of equal spins: the field is a singlet perturbation, so \(\mathbf U^{\alpha} = \mathbf U^{\beta}\) and the prefactor becomes \(-4\). Three right-hand sides (one per field direction) give the whole tensor. They are solved together, not one after another (\"Many Right-Hand Sides at Once\" below).

**Code path**

`polarizability .true.` in `%begin_control`, in either binary. One function assembles \(\boldsymbol\alpha\), `Properties::polarizability_from_response` (`src/populations/polarizability.cpp`). It forms the dipole integrals in the working basis, projects them per spin, and hands all three field directions to one **response solver**: `static_response_solver`, a block GMRES over the three right-hand sides. The two methods differ only in the operator the solver applies:

- **HF** (`compute_scf_polarizability`): the SCF's own `OrbitalHessian`, the same operator as the MP2 Z-vector, applied to all three columns at once (`OrbitalHessian::apply`). Under RI-JK it is the fitted operator.
- **KS** (`compute_ks_polarizability`, `src/dft/ks_response.cpp`): the spin-conserving KS \(\mathbf A + \mathbf B\) with the analytic \(f_{xc}\) kernel (LDA, GGA, meta-GGA, global and range-separated hybrids), again on all columns at once. RKS solves the stacked \(\alpha/\beta\) system with equal right-hand sides. The operator comes from `build_spin_conserving_ks_hessian`, which the RKS and UKS stability analyses use too.

The lesson is the same one as the frequency loop's: the stability analyses and the polarizability all need "the KS orbital Hessian at the converged reference", and when the stability code had two hand-built copies of it, the polarizability would have needed a third. Instead there is one builder, which for RKS also owns the polarized libxc handles the operator points to (behind `unique_ptr`, so moving the result does not leave dangling pointers).

The report prints the tensor, the isotropic mean \(\bar\alpha = \tfrac13\mathrm{tr}\,\boldsymbol\alpha\) and the anisotropy

\[
\Delta\alpha = \sqrt{\tfrac12\big[(\alpha_{xx}-\alpha_{yy})^2 + (\alpha_{yy}-\alpha_{zz})^2 + (\alpha_{zz}-\alpha_{xx})^2 + 6(\alpha_{xy}^2+\alpha_{yz}^2+\alpha_{xz}^2)\big]},
\]

and writes `polarizability_au` to the results JSON. ROHF gives the static α on its own orbital Hessian (α = ½ bᵀ A⁻¹ b, b_pq = 2(n_q − n_p) D_pq, with n the spin-summed occupations), and its dynamic α as described in "The Dynamic ROHF Response" below. PCM, double hybrids (their polarizability needs the PT2 response) and non-single-point runs are refused.

**How it is checked**

Two independent references, and why each is there:

- **Finite field, against the analytic dipole.** \(\alpha_{kl} \approx [\mu_k(+h\,\hat e_l) - \mu_k(-h\,\hat e_l)]/2h\). Differencing the analytic dipole is a *first* difference, about 100× more accurate at the same step than a second difference of the energy. At \(h = 10^{-3}\) every component agrees to \(\le 5.5\times10^{-5}\) a.u. Is that residual truncation or a kernel bug? Halve the step: truncation falls as \(h^2\), a bug does not. For B3LYP it falls \(4.42\times10^{-5} \to 1.10\times10^{-5}\), exactly 4×.
- **`pyscf-properties`.** Every element agrees to all 8 printed decimals for HF, LDA, B3LYP, PBE and CAM-B3LYP, Cartesian and spherical (6-31G\*; plain 6-31G has no \(d\) shells, so its spherical and Cartesian sets coincide and would test nothing). For KS this holds only on the same grid, the unpruned \(150\times590\) grid of the reference. On Planck's default `fine` grid the two codes differ by \(4\times10^{-6}\)–\(6\times10^{-5}\) a.u., all of it grid. A KS property compared across codes is a comparison of grids first.

The polarizability is the first half of Raman intensities, which need \(\partial\boldsymbol\alpha/\partial Q\) along each normal mode; Section 21 computes \(\boldsymbol\alpha\) at every displaced geometry of the frequency loop.

### Dynamic Polarizability \(\boldsymbol\alpha(\omega)\)

A laser field oscillates, \(F(t) = F\cos\omega t\), and the molecule's response at the laser frequency is \(\boldsymbol\alpha(\omega)\), not the static \(\boldsymbol\alpha(0)\). Raman measured with a 532 nm laser samples \(\boldsymbol\alpha\) at \(\omega = 0.0856\) a.u.

**Theory.** Let the occupied orbitals respond at \(+\omega\) and \(-\omega\) with amplitudes \(\mathbf X\) and \(\mathbf Y\). Time-dependent HF (or KS) linear response is

\[
\begin{pmatrix}\mathbf A & \mathbf B\\ \mathbf B & \mathbf A\end{pmatrix}
\begin{pmatrix}\mathbf X\\ \mathbf Y\end{pmatrix}
- \omega\begin{pmatrix}\mathbf 1 & 0\\ 0 & -\mathbf 1\end{pmatrix}
\begin{pmatrix}\mathbf X\\ \mathbf Y\end{pmatrix}
= -\begin{pmatrix}\mathbf D\\ \mathbf D\end{pmatrix}.
\]

The same \(\mathbf A\) and \(\mathbf B\) appear in TDDFT (Section 22), where setting the right-hand side to zero gives the excitation energies. Adding and subtracting the two rows, with \(\mathbf U = (\mathbf X+\mathbf Y)/2\) and \(\mathbf W = (\mathbf X-\mathbf Y)/2\):

\[
(\mathbf A+\mathbf B)\,\mathbf U - \omega\,\mathbf W = -\mathbf D,
\qquad
(\mathbf A-\mathbf B)\,\mathbf W - \omega\,\mathbf U = 0,
\]

and \(\boldsymbol\alpha(\omega)\) assembles from \(\mathbf U\) exactly as the static one does. At \(\omega = 0\) the second equation gives \(\mathbf W = 0\) and the first is the static CPHF equation, so the static code is a special case rather than a separate path.

**What is new is \(\mathbf A - \mathbf B\).** \(\mathbf A+\mathbf B\) acts on a *symmetric* trial density \(\mathbf M + \mathbf M^{T}\) (\(\mathbf M = \mathbf C_v\mathbf x\mathbf C_o^{T}\)): a real orbital rotation changes the density. \(\mathbf A-\mathbf B\) acts on the *antisymmetric* combination \(\mathbf M - \mathbf M^{T}\). An antisymmetric matrix has no diagonal and contributes nothing to \(\rho(\mathbf r)\), so every term that depends only on the density vanishes: the Coulomb potential and the XC kernel. Only exact exchange survives, because \(K_{\mu\nu} = \sum_{\lambda\sigma}(\mu\lambda|\nu\sigma)P_{\lambda\sigma}\) mixes indices across the two electrons:

\[
\big((\mathbf A-\mathbf B)\mathbf x\big)^{\sigma}_{ai} = (\epsilon_a-\epsilon_i)\,x^{\sigma}_{ai}
- c_x\big[\mathbf C_v^{T}\,\mathbf K(\mathbf M_\sigma - \mathbf M_\sigma^{T})\,\mathbf C_o\big]_{ai}.
\]

For HF \(c_x = 1\). For a global hybrid it is the exact-exchange fraction, and a range-separated hybrid adds its short-range term. For a pure functional \(\mathbf A-\mathbf B\) is just the orbital-gap diagonal. The same expression holds for RHF (one block) and UHF (per spin).

**Code path.** `OrbitalHessian::apply_pair` (HF) and `build_uks_orbital_hessian_pair_op` (KS, `src/dft/ks_orbital_hessian.cpp`) apply \(\mathbf A+\mathbf B\) to one block and \(\mathbf A-\mathbf B\) to another in the same integral pass: the symmetric densities' \(J\) and \(K\) channels and the antisymmetric densities' \(K\) channels go into one batched Fock build, so each GMRES iteration of the dynamic solve costs one pass, not two. Plain \(\mathbf A+\mathbf B\) is the case with no \(\mathbf A-\mathbf B\) block. For a functional with only short-range exact exchange (HSE06, \(c_{\text{fr}}=0\)) the Coulomb pass carries no \(\mathbf A-\mathbf B\) channels and the short-range pass carries both halves. They need an exchange build that accepts a non-symmetric density. `SCF::fock_batch`
(`src/scf/fock_build.cpp`) provides it: the fused direct loop accumulates \(K_{ac} \mathrel{+}= P_{bd}\,(ab|cd)\) for every distinct orbit tuple, which assumes nothing about \(\mathbf P\)'s symmetry, and the RI-JK builder takes its dense form. Two traps were checked rather than assumed: the loop's final \((\mathbf G + \mathbf G^{T})/2\) runs only for symmetric densities, and \(\mathbf K\) of an antisymmetric density is itself antisymmetric, so the packing must take the \((a,i)\) element, not \((i,a)\). The KS stability code's packer takes \((i,a)\), which is harmless only for symmetric matrices. `Properties::frequency_response_solver` solves the coupled pair as one symmetric \(2n\) system by GMRES, calling the paired action (`ResponsePair::paired`) once per iteration, preconditioned with the orbital gaps on both halves. `laser_wavelength` (nm) in `%begin_control` turns it on for `polarizability` and `raman`.

**Near a resonance.** \(\boldsymbol\alpha(\omega)\) has poles at the excitation energies. Below the first one, \(\boldsymbol\alpha(\omega)\) grows smoothly from \(\boldsymbol\alpha(0)\). Above it the response changes sign, and a diagonal element can turn negative. The water cation has an excitation near 2 eV, so at 532 nm (2.33 eV) its \(\alpha_{yy}\) comes out negative: that is the resonance, not a bug. Its fixtures use 1064 nm instead. Resonance Raman needs damped response (a complex \(\omega\)) and is out of scope.

### The Dynamic ROHF Response

ROHF has no \(\mathbf X\)/\(\mathbf Y\) amplitudes per spin to borrow from TDHF: one set of spatial orbitals serves both spins, and its rotations come in the three blocks of "ROHF Stability" (Section 6). The dynamic response has to be derived for that parametrization directly, and the derivation shows two things the RHF/UHF form hides: where \(\mathbf A - \mathbf B\) comes from, and why the pair system needs a metric.

**Theory: let the common orbitals rotate in time.** Write the time-dependent ROHF determinant as the reference with its orbitals rotated by a complex generator,

\[
\mathbf C(t) = \mathbf C\, e^{\mathbf K(t) + i\mathbf L(t)},
\]

\(\mathbf K\) real antisymmetric and \(\mathbf L\) real symmetric, both over the three nonredundant blocks (\(\mathbf K + i\mathbf L\) is anti-Hermitian, so the rotation is unitary). In second quantization this is \(e^{\hat\kappa}|0\rangle\) with \(\hat\kappa = \sum_{pq}(K + iL)_{pq}E_{pq}\), and \(E_{pq} = \sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}\) is spin-free: whatever the field does, the state stays an eigenfunction of \(\hat S^2\). The quasienergy \(\langle\Phi|\hat H + \hat V(t) - i\partial_t|\Phi\rangle\), expanded to second order, has three parts:

- the energy, \(\tfrac12\mathbf K^{T}\mathbf H_{KK}\mathbf K + \tfrac12\mathbf L^{T}\mathbf H_{LL}\mathbf L\), with \(\mathbf H_{KK}\) the Hessian along real rotations and \(\mathbf H_{LL}\) along imaginary ones (no cross term for a real reference);
- the field, \(F(t)\,\mathbf b^{T}\mathbf K\): the dipole is real, so it moves only the real rotations;
- the time-derivative term. With \(\langle 0|[E_{pq}, E_{rs}]|0\rangle = \delta_{qr}\delta_{ps}(n_p - n_q)\) it becomes \(-\sum_k m_k(K_k\dot L_k - L_k\dot K_k)\), with \(m_k = n_p - n_q\) the difference of the *spin-summed* occupations of the pair.

That last factor is the metric. For a closed-shell rotation \(m = 2\) everywhere, a constant that divides out, so RHF never shows it. For ROHF it varies by block:

| Block | \(n_p - n_q\) |
|---|---|
| virtual ← closed | 2 |
| virtual ← open | 1 |
| open ← closed | 1 |

The Euler–Lagrange equations for \(\mathbf K\) and \(\mathbf L\) at frequency \(\omega\), in Planck's convention \(\mathbf A\pm\mathbf B = \tfrac12\mathbf H_{KK}, \tfrac12\mathbf H_{LL}\) and with the same \(\mathbf b\) as the static ROHF \(\boldsymbol\alpha\), are

\[
(\mathbf A+\mathbf B)\,\mathbf U - \omega\,\mathbf M\mathbf W = -\mathbf b,
\qquad
(\mathbf A-\mathbf B)\,\mathbf W - \omega\,\mathbf M\mathbf U = 0,
\qquad
\alpha = -\tfrac12\,\mathbf b^{T}\mathbf U,
\]

the RHF/UHF pair with \(\mathbf M = \mathrm{diag}(m_k)\) in place of the identity. Eliminating \(\mathbf W\) gives \(\big[(\mathbf A+\mathbf B) - \omega^2\mathbf M(\mathbf A-\mathbf B)^{-1}\mathbf M\big]\mathbf U = -\mathbf b\), whose poles are the excitation energies of the model. At \(\omega = 0\) the metric drops out entirely: the static α is blind to it.

**\(\mathbf A - \mathbf B\) is the Hessian along an imaginary rotation.** The real rotation \(e^{\kappa}\) gives the operator of Section 6. For \(e^{i\lambda}\), \(\lambda\) symmetric, carry every factor of \(i\) by hand:

- the rotation densities are \(i[\lambda, n_\sigma]\), and \([\lambda, n_\sigma]\) is *antisymmetric*;
- an antisymmetric density has no diagonal and no \(\rho(\mathbf r)\), so \(\mathbf J\) vanishes and the two-electron part is \(-\mathbf K(\mathbf D_\sigma)\), exactly as in the RHF/UHF \(\mathbf A - \mathbf B\) above;
- the Fock part keeps the same commutator form with \(\lambda\) for \(\kappa\), and the two factors of \(i\) multiply to \(-1\) in the packing:

\[
\mathbf Y = \sum_\sigma \tfrac12\big([d_\sigma, F_\sigma] + [n_\sigma, [F_\sigma, \lambda]]\big) + [n_\sigma, G_\sigma],
\quad G_\sigma = -\mathbf C^{T}\mathbf K(\mathbf D_\sigma)\mathbf C,
\quad \big((\mathbf A-\mathbf B)y\big)_{pq} = -\tfrac12(Y_{qp} + Y_{pq}).
\]

Compare \(\tfrac12(Y_{qp} - Y_{pq})\) for \(\mathbf A+\mathbf B\): the sign and the symmetry of the packing are the whole difference. In the closed-shell limit \(\mathbf A_{\text{ROHF}} = 2\mathbf A_{\text{RHF}}\), \(\mathbf b = 4\mathbf D\) and \(\mathbf M = 2\), which divide out to the RHF pair exactly.

**What the response leaves out, and why that is not its fault.** A closed→virtual excitation from an open shell has two spin couplings of the right total spin; \(E_{ai}|0\rangle\) is one fixed combination, and the other (the open shell recoupled) is outside the span of single \(E_{pq}\). It is tempting to call this a defect of the response, but the derivation above is the time-dependent variational principle applied to the ROHF determinant itself, so this response is the complete linear response of the ROHF model, and its static limit is exactly the ROHF energy's second derivative in the field. The second coupling belongs to a different wavefunction. The ROHF determinant is not even stationary along it: in the water cation's full determinant space the Brillouin condition holds along every \(E_{ai}\) to \(2\times10^{-11}\), while the second coupling couples to the reference by up to 0.069 \(E_h\). A response built on that direction would not be the response of any stationary energy. TD-UHF contains both couplings, on a spin-contaminated reference; it agrees with this response to 0.3–0.5 % where UHF is nearly pure (water cation, CH\(_3\)) and parts from it as the contamination grows, 30 % in the static α of CN (\(\langle S^2\rangle = 1.26\)).

The same response has a literature: it is the "half-open-shell" time-dependent coupled HF of Hettema and Wormer (J. Chem. Phys. 93, 3389, 1990), derived as the single-configuration case of Olsen and Jørgensen's MCSCF response (J. Chem. Phys. 82, 3235, 1985). Their Eq. 21 is the metric above.

**Code path.** `OrbitalHessian::apply_rohf_pair` ([src/post_hf/orbital_hessian.cpp](../src/post_hf/orbital_hessian.cpp)) builds the plus columns' \(\kappa\) and the minus columns' \(\lambda\) from the same packed vectors (both put \(x\) in the strictly lower triangle; \(\kappa\) mirrors it with \(-\), \(\lambda\) with \(+\)) and sends their \(J/K\) and \(K\)-only channels through one `SCF::fock_batch` pass, so `apply_pair` costs one integral pass, as for RHF and UHF. `OrbitalHessian::metric()` returns \(\mathbf M\) in that packing, and `ResponsePair::metric` carries it into `solve_frequency_response`. An empty metric means the identity and runs the RHF/UHF arithmetic unchanged, so no other path moved. `rohf_polarizability` ([src/populations/polarizability.cpp](../src/populations/polarizability.cpp)) solves the pair when `laser_wavelength` is set.

**How it is checked.** No program at hand computes this response (PySCF has no ROHF response; Psi4's TDSCF refuses ROHF), so the references were built:

- **An independent prototype** on PySCF integrals (`tests/pyscf/rohf_dynamic_response_prototype.py`), written from the quasienergy above in real variables, matrix-free, sharing no code with Planck. It equals `pyscf-properties` RHF α(ω) for a closed shell to \(10^{-10}\).
- **A determinant-space construction** (`tests/pyscf/rohf_response_q1.py`): single-CSF MCSCF response from commutators in the full CI space of the water cation / STO-3G, with no orbital algebra at all. The prototype equals it to \(2\times10^{-10}\) from the static limit to 532 nm, which lies just above the first pole.
- **The published numbers.** Hettema and Wormer give Cauchy moments, \(\alpha(\omega) = \sum_k \omega^{2k}S(-2k-2)\), for NH, OH\(^+\) and the N atom in their own basis (rebuilt from NASA technical memoranda, `basis-sets/hettema-wormer-1990`). The prototype reproduces \(S(-4)\) and \(S(-6)\) to \(\le 1.4\times10^{-4}\).
- **Planck against all of these**, to every printed digit, including the closed-shell limit against `pyscf-properties`.

The lesson is in which number tests what. A wrong metric (\(\mathbf M = 1\)) leaves NH's static \(S(-2)\) untouched and moves \(S(-4)\) by 18 %: the static α, the number every earlier ROHF gate used, cannot see the one structural change of the dynamic response. A frequency-dependent reference was required, and the Cauchy moments, a ladder of frequency derivatives, test it more sharply than α at any single \(\omega\).

**Raman, for free.** Section 21's semi-numerical Raman differences \(\boldsymbol\alpha\) along the displacements of the frequency loop, and it gets \(\boldsymbol\alpha\) from `compute_scf_polarizability`, which already dispatches ROHF to `rohf_polarizability`. So once the ROHF α existed, static and dynamic, ROHF Raman needed no code, only the removal of a refusal whose stated reason ("no ROHF orbital Hessian for the polarizability") had stopped being true, and gates. The analytic ROHF Hessian has no polarizability derivatives, so `hessian auto` sends ROHF Raman runs to the semi-numerical Hessian. The reference repeats the same finite differences on PySCF quantities: its analytic ROHF gradient and dipole, and the prototype's α at each displaced geometry. Singlet ROHF H\(_2\)O\(_2\) reproduces the RHF Raman spectrum digit for digit, static and at 532 nm.

### Many Right-Hand Sides at Once: the Block Response Solve

A polarizability is three linear solves with the same operator, one per field direction. Each GMRES iteration applies the operator once, and an application is a Fock build (plus, for KS, a pass over the grid). Raman needs \(\boldsymbol\alpha\) at every displaced geometry of the frequency loop, so it pays those solves dozens of times. Solved one direction at a time, Raman on water 6-31G\* cost 3.7× a plain frequency run for RHF and 15× for RKS B3LYP.

The three solves differ only in their right-hand sides, and the expensive part of an application, reading the two-electron integrals, does not depend on the density at all. Three ideas share that work.

**1. One integral pass for many densities.** The fused Fock loop computes each canonical integral \((ij|kl)\) and spreads it over its 8-fold orbit into \(\mathbf J\) and \(\mathbf K\). Nothing stops it from spreading the same value into several outputs. A batch is a list of channels `FockChannel {Pj, cj, Pk, ck}` (`src/integrals/fock_accumulate.h`), each producing

\[
\mathbf G_c = c_j\,\mathbf J[\mathbf P_j] + c_k\,\mathbf K[\mathbf P_k],
\]

so the integral is computed once and read by every channel. It is one more terminal-accumulate *mode* of the existing loop, not a copy of it, so every engine, screening rule, symmetry mode and the MPI reduce come for free. The older modes turn out to be fixed channel sets: RHF is \(\{\mathbf P, 1, \mathbf P, -\tfrac12\}\), each UHF spin \(\{\mathbf P_t, 1, \mathbf P_\sigma, -1\}\). A one-channel batch even performs the same floating-point operations as the old RHF and UHF builds. That is why `OrbitalHessian`'s single-vector action, used by the MP2 Z-vector and SOSCF, can simply be the one-column case of the batched one.

**2. One operator application per GMRES iteration, not two.** The original solver applied the operator to each new Krylov direction and then again to the updated iterate, to check the true residual. But \(\mathbf A\) is linear, and the iterate is \(\mathbf x = \mathbf x_0 + \mathbf Z\mathbf y\) with \(\mathbf Z\) the directions just applied, so

\[
\mathbf A\mathbf x = \mathbf A\mathbf x_0 + (\mathbf A\mathbf Z)\,\mathbf y
\]

comes from products already in hand. `DFT::Response::gmres_batch` (`src/base/response_gmres.h`) computes the residual that way and spends a fresh application only to *confirm* a column whose residual passes. If the confirmed residual disagrees (rounding drift), the column restarts from it. Every response solve had been paying about twice the applications it needed, and nobody noticed, because solvers are usually judged by iteration counts. Count operator applications instead.

The same routine runs the \(k\) solves in lockstep: each iteration collects one new direction from every unconverged column and applies the operator to all of them in one batched call.

**3. Measure before optimizing the KS operator.** For KS the obvious lever is the integral pass again. Timing the parts of one RKS B3LYP polarizability said otherwise: the \(f_{xc}\) kernel on the grid took 2.08 s, \(\mathbf J\) and \(\mathbf K\) together 0.04 s. The kernel's loop over 128-point blocks ran on one thread and re-read the AO values for every vector. `UKSXCKernel::apply_batch` (`src/dft/analytic_hessian.cpp`) now handles every trial density in one grid pass and runs threaded. Its blocks go into fixed bins that are summed in bin order, so the result does not depend on the thread count. One small trick is worth knowing: the kernel matrix is \(\mathbf Z + \mathbf Z^{T}\) with \(\mathbf Z = \boldsymbol\phi^{T}(\tfrac12\boldsymbol\phi\circ\mathbf c + \mathbf p)\). The LDA term \(\boldsymbol\phi^{T}(\boldsymbol\phi\circ\mathbf c)\) is symmetric, so half of it plus its transpose restores it, and the GGA pair \(\boldsymbol\phi^{T}\mathbf p + \mathbf p^{T}\boldsymbol\phi\) is already a transpose pair. That makes one matrix product per block cover every trial density.

| Water 6-31G\*, 18 displacements | Raman, one direction at a time | Raman, block solve |
|---|---|---|
| RHF | 1.16 s (3.7× a frequency run) | 0.56 s (1.7×) |
| RKS B3LYP, unpruned 150 × 590 grid | 89.1 s (15×) | 18.8 s (2.8×) |

The shared integral pass is also exactly what an analytic Hessian needs: its \(3N\) coupled-perturbed solves are the same situation with more right-hand sides (Section 21, "Toward an Analytic Hessian").

### RMP2 Natural Orbitals

**Theory**

Natural orbitals (NOs) diagonalise the one-particle density matrix (1-PDM).  For RMP2, the unrelaxed 1-PDM in the MO basis has two non-trivial blocks.

*Occupied–occupied block* (correlation-induced depopulation of occupied MOs):

\[
\Gamma_{ij}^{oo} = -\frac{1}{2}\sum_{kab} t_{ik}^{ab}\,t_{jk}^{ab}
\]

where \(t_{ij}^{ab} = \langle ij \| ab \rangle / (\varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b)\) are the MP2 doubles amplitudes in antisymmetrised form.

*Virtual–virtual block* (correlation-induced population of virtual MOs):

\[
\Gamma_{ab}^{vv} = \frac{1}{2}\sum_{ijc} t_{ij}^{ac}\,t_{ij}^{bc}
\]

The full unrelaxed 1-PDM (including the reference) is assembled as

\[
\gamma_{ij} = 2\delta_{ij} + \Gamma_{ij}^{oo} + (\Gamma^{oo})_{ji}, \qquad \gamma_{ab} = \Gamma_{ab}^{vv} + (\Gamma^{vv})_{ba}
\]

(the factor of 2 accounts for the closed-shell occupation; off-diagonal terms symmetrise the matrix).  Diagonalising \(\gamma\) yields eigenvalues \(n_p\) (natural occupation numbers) and eigenvectors \(U\).  The natural orbitals in the AO basis are \(\tilde{C} = C U\), where \(C\) is the RHF MO coefficient matrix.

For the reference wavefunction alone, \(\gamma_{ii} = 2\) for occupied and \(\gamma_{aa} = 0\) for virtual MOs; the MP2 correction shifts occupation numbers away from 0 and 2.

**Code path**

`rmp2_make_natural_orbitals` in `src/post_hf/mp2.cpp` (calling `rmp2_make_rdm1` in `src/post_hf/mp2_rmp2.cpp`) takes a converged `RMP2Result` (from `rmp2_kernel` in `src/post_hf/mp2_rmp2.cpp`):

1. Builds the unrelaxed correlated 1-RDM in the MO basis via `rmp2_make_rdm1(result, false)`.
2. Diagonalises it with `Eigen::SelfAdjointEigenSolver` and reorders eigenpairs by descending occupation.
3. Returns an `RMP2NaturalOrbitals` carrying `occupations`, `coefficients_mo` (the transformation \(U\)) and `coefficients_ao` (\(\tilde C = C U\)), which the logger formats and prints.

### MO Symmetry Labels

**Theory**

When point-group symmetry is active, each MO is labelled with an irreducible representation (irrep) of the molecule's point group.  The assignment exploits the fact that an MO \(\phi_p = \sum_\mu C_{\mu p}\chi_\mu\) belongs to irrep \(\Gamma\) if and only if

\[
\hat{R}\,\phi_p = \chi_\Gamma(R)\,\phi_p \quad \forall\, R \in G
\]

where \(\chi_\Gamma(R)\) is the character of \(R\) in irrep \(\Gamma\).  In practice, the algorithm:

1. For each symmetry operation \(R\), builds the \(N_b \times N_b\) AO representation matrix \(D^R\) that expresses how the Cartesian AO basis transforms under \(R\) (atom permutation composed with Cartesian angular momentum rotation).
2. Forms the MO representation matrix \(D^R_{MO} = C^\dagger D^R C\).
3. The diagonal element \((D^R_{MO})_{pp}\) is the character of \(R\) in the "reducible representation" spanned by MO \(p\).
4. Projects this set of characters onto each irrep using the character orthogonality theorem:

\[
c_\Gamma^{(p)} = \frac{1}{|G|}\sum_R \chi_\Gamma(R)^*\,(D^R_{MO})_{pp}
\]

The irrep with the largest projection coefficient (closest to 1.0) is assigned.

**AO transformation matrix construction**

`build_ao_transform` in `src/symmetry/mo_symmetry.cpp` constructs \(D^R\) from:
- **Atom permutation**: `build_permutation` finds, for each atom \(a\), the image atom \(b = \pi(a)\) under the operation matrix \(M_R\) (obtained from `sop_to_matrix`).
- **Angular-momentum rotation**: `angular_coeff(M_R, lx, ly, lz, ax, ay, az)` computes the coefficient of the target Cartesian function \((a_x,a_y,a_z)\) in the image of source function \((l_x,l_y,l_z)\) under \(M_R\), via a multinomial expansion of \((M_R^{-1}\mathbf{v})^{l_x}_x (M_R^{-1}\mathbf{v})^{l_y}_y (M_R^{-1}\mathbf{v})^{l_z}_z\).
- **Component-norm ratio**: because different Cartesian functions within the same shell (e.g. \(d_{xx}\) vs \(d_{xy}\)) carry different normalisation constants, each matrix element is corrected by \(\mathtt{norm\_target}/\mathtt{norm\_source}\).

The full assign pipeline (`assign_mo_symmetry` in `src/symmetry/mo_symmetry.cpp`)
returns `std::expected<void, std::string>` and populates
`calculator._info._scf.{alpha,beta}.mo_symmetry` in place: for finite point
groups it transforms Cartesian MOs via `T_cs * C` (when in Cartesian mode) and
delegates to libmsym's `msymSymmetrySpeciesComponents`, while for linear point
groups (`assign_mo_symmetry_linear`) it uses `build_ao_transform` to evaluate
\(\mathbf c_i^\top (\mathbf S \mathbf D^R) \mathbf c_i\).

### Cartesian-to-Spherical MO Transformation

**Why it is needed**

Planck supports both Cartesian and real spherical-harmonic Gaussian bases
(`basis_type cartesian | spherical`, §10). For angular momentum \(L\), there
are \((L+1)(L+2)/2\) Cartesian basis functions (e.g. 6 for \(d\), 10 for \(f\))
but only \(2L+1\) real spherical harmonics. libmsym — the external library used
to assign irrep labels for finite point groups — requires the basis functions
presented to it to be real spherical harmonics. When a calculation runs in the
Cartesian working basis, the MO coefficients that come out of the SCF must
therefore be transformed to real spherical harmonics before being passed to
libmsym (in spherical mode, the MOs are already in the spherical basis and the
transform is skipped).

**The transformation matrix**

For each shell of angular momentum \(L\), every real spherical harmonic \(Y_L^m\) with \(m = -L,\ldots,+L\) can be written as a fixed linear combination of the \((L+1)(L+2)/2\) Cartesian monomials:

\[
Y_L^m(\mathbf r) = \sum_{l_x+l_y+l_z=L} T^{(L)}_{m,\,(l_x l_y l_z)}\; x^{l_x} y^{l_y} z^{l_z} e^{-\alpha r^2}
\]

These coefficients are purely geometric and tabulated analytically.  For a basis with shells \(s = 1,\ldots,N_{sh}\), the per-shell matrices are assembled into a block-diagonal transformation matrix

\[
T^+ \in \mathbb{R}^{N_{sph} \times N_{cart}}, \qquad N_{sph} = \sum_s (2L_s+1), \quad N_{cart} = \sum_s \frac{(L_s+1)(L_s+2)}{2}
\]

where the \(s\)-th diagonal block \(T^+_s \in \mathbb{R}^{(2L_s+1)\times n_{cart,s}}\) is the pseudoinverse \((T_s^\top T_s)^{-1} T_s^\top\) of the Cartesian-to-spherical expansion matrix \(T_s\).  The pseudoinverse discards the "extra" \(r^2\)-contaminated subspace that Cartesian Gaussians span for \(L \geq 2\).

**Applying the transformation**

Given the \(N_{cart} \times N_{MO}\) matrix \(\mathbf C\) of Cartesian MO coefficients, the spherical-basis coefficients are

\[
\mathbf C_{sph} = T^+\, \mathbf C \qquad (N_{sph} \times N_{MO})
\]

Each column of \(\mathbf C_{sph}\) is then a set of real-spherical-harmonic expansion coefficients for one MO.

**Where the coefficients come from**

`HartreeFock::BasisFunctions::cart_to_sph_block(L)` in `src/basis/spherical.cpp`
(imported into `src/symmetry/mo_symmetry.cpp`) returns the analytical block for
\(L = 0 \dots 5\) and uses the recurrence (`cart_to_sph_block_recurrence`) for
\(L = 6\) (`I` shells):

| \(L\) | Cartesian functions | Spherical harmonics | Extra (discarded) |
|--------|---------------------|---------------------|-------------------|
| 0 (S)  | 1                   | 1                   | 0                 |
| 1 (P)  | 3                   | 3                   | 0                 |
| 2 (D)  | 6                   | 5                   | 1 (\(r^2\) contamination) |
| 3 (F)  | 10                  | 7                   | 3                 |
| 4 (G)  | 15                  | 9                   | 6                 |
| 5 (H)  | 21                  | 11                  | 10                |
| 6 (I)  | 28                  | 13                  | 15                |

For \(L \leq 1\) the Cartesian and spherical spaces are identical and \(T^+\) is simply a (possibly trivial) reordering matrix.

**Putting it all together: the classify lambda**

`assign_mo_symmetry` (`src/symmetry/mo_symmetry.cpp`) defines a `classify` lambda that:

1. Computes `const Eigen::MatrixXd C_sph = spherical ? C : (T_cs * C);` so Cartesian MOs are converted to spherical while spherical-mode MOs are used directly.
2. Reorders the rows of `C_sph` from Planck's shell ordering into libmsym's internal basis-function ordering using a pre-built `to_internal` index map.
3. Calls `msymSymmetrySpeciesComponents` with the reordered coefficient vector to obtain, for each MO, a weight per irreducible representation.
4. Assigns the irrep label corresponding to the largest weight.

**Important: the SCF is unaffected**

This conversion is done only inside `assign_mo_symmetry`, immediately before the libmsym call. The stored MO coefficients in `SpinChannel.mo_coefficients` remain in the calculation's working basis (Cartesian or spherical) throughout — the conversion in Cartesian mode is ephemeral.

**Verification tip**

If \(T^+\) is correct, the inner product \(\mathbf C_{sph}^\top \mathbf C_{sph}\) restricted to the occupied block should equal the identity (orthonormal MOs), and the total norm of each MO column should be preserved.  Any error in the hardcoded \(T^+\) blocks shows up immediately as an MO being assigned to the wrong irrep (or split across two irreps).

---

## 26. Checkpoint and Restart

This chapter mixes a general restart idea with concrete file-format details.
The projection concept below is broadly applicable; the checkpoint layout is
Planck-specific.

### Binary Checkpoint Format

The checkpoint file (`*.hfchk`) stores:

- An 8-byte magic string and a format version (currently 9; versions 2–9 load; version 8 added ECP core counts and version 9 added natural orbitals)
- Molecular geometry (standard-orientation, Bohr), atomic numbers, and from
  version 8 each atom's ECP core-electron count
- Basis set name
- Density matrices (alpha and optionally beta)
- Total SCF energy
- Optional geometry optimization metadata

### Cross-Basis Density Projection

When restarting from a checkpoint computed with a smaller basis
(e.g., STO-3G) to a larger basis (e.g., 6-31G*), the stored density matrix
cannot be used directly. Planck projects the old density into the new basis
using the cross-overlap matrix:

\[
S^{\text{cross}}_{\mu\nu} = \langle \chi^{\text{large}}_\mu | \chi^{\text{small}}_\nu \rangle
\]

Rather than projecting the density matrix directly with \((S^{LL})^{-1}\),
`HartreeFock::Checkpoint::project_density` (`src/io/checkpoint.cpp`) projects
the occupied MOs \(\mathbf C_{\text{occ}}\) into the orthogonalized large
basis (\(\mathbf X_{\text{large}} = (\mathbf S^{LL})^{-1/2}\)), computes the
thin SVD of the overlap-projected occupied space, and rebuilds an orthonormal
projected density:

\[
\mathbf O = \mathbf X_{\text{large}}^{\mathsf T} \mathbf S^{\text{cross}} \mathbf C_{\text{occ}}
= \mathbf U \boldsymbol\Sigma \mathbf V^{\mathsf T},
\qquad
\mathbf C_{\text{proj}} = \mathbf X_{\text{large}} \mathbf U \mathbf V^{\mathsf T},
\qquad
\mathbf P^{\text{large}} = f\, \mathbf C_{\text{proj}} \mathbf C_{\text{proj}}^{\mathsf T}
\]

(with \(f = 2\) for RHF and \(f = 1\) per spin channel for UHF/ROHF). The
cross-overlap matrix is computed by `_compute_cross_overlap` in `os.cpp`. This
Löwdin-style SVD projection produces an idempotent, orthonormal initial density
in the new basis, significantly reducing the number of SCF iterations required.

### Restart and Effective Core Potentials

A density is only meaningful for the electron count it was converged with. An
ECP removes core electrons, so the same molecule holds 54 electrons in an
all-electron iodine basis (3-21G) and 26 in def2-SVP. The projection above
cannot see this: it maps orbitals between bases, and both bases happily
represent the stored occupied orbitals. Planck therefore stores each atom's
ECP core count in the checkpoint (version 8) and compares it with the current
basis. A same-basis load with different counts is refused, and a cross-basis
restart between different cores falls back to the core-Hamiltonian guess.
Files older than version 8 read as "no ECPs", which is exact rather than a
guess: ECP calculations were refused before version 8 existed.

**A fallback has to restore the state the normal path would have built.**
Gating this exposed an older bug. The projection branch computes Cartesian
\(\mathbf S\) and \(\mathbf H_\text{core}\) and lifts them to the spherical
working basis only when the projection succeeds. When it failed, for any
reason, the driver switched to the core guess but kept the Cartesian
matrices, so a spherical SCF ran on matrices of the wrong basis and diverged.
Any failed spherical projection would have hit it; no test had ever made one
fail. The fallback now discards them and lets the ordinary one-electron block
run.

---

## 27. Execution Flow of a Typical Run

```
hf_driver.cpp  (invoked from driver.cpp via HartreeFock::Driver::run)
  parse_input()                → Calculator._scf, _basis, _geometry, etc.  (driver.cpp)
  prepare_coordinates()        → molecule._coordinates (Bohr)
  checkpoint restore (if any)  → geometry / density
  detectSymmetry()             → molecule._standard (Bohr), _point_group
  read_gbs_basis()             → shells, basis functions, normalization
  build_shellpairs()           → shell_pairs[0..nb*(nb+1)/2-1]
  _compute_1e()                → S, T  (os.cpp)
  _compute_potential()         → V = V_ne + U_ECP  (os.cpp, ecp.cpp; base.h)
  H_core = T + V
  build_sao_basis()            → U, block sizes, irrep names
  update_integral_symmetry()   → _integral_symmetry_ops

  if Conventional SCF:
      _compute_2e()            → _eri[nb^4]  (os.cpp)

  run_rhf(), run_uhf(), or run_rohf()  → C, ε, P, E_SCF  (scf.cpp)
      each iteration:
          G = _compute_fock_rhf(eri, P) or _compute_2e_fock(shell_pairs, P)
          F = H_core + G
          DIIS.push(F, e)
          if SOSCF window active (RHF, UHF, or ROHF, §7):
              g, A = build orbital gradient/Hessian from PREVIOUS C, THIS F
                     (OrbitalHessian, orbital_hessian.cpp — applied, never formed)
              solve_augmented_hessian(g, A) → κ  (scf/aug_hessian.h, shared with CASSCF)
              C = apply_orbital_rotation(C_prev, κ)   → new C directly (per spin for UHF)
          else:
              F' = X^T F X
              diagonalize F' → C', ε
              C = X C'
          rebuild P
          check convergence

  if post_hf == RMP2:
      AO→MO transform → (ia|jb) MO integrals
      rmp2_kernel()            → E_MP2
  elif post_hf == UMP2:
      AO→MO transform in α/β blocks
      ump2_kernel()            → E_UMP2
  elif post_hf == RCCSD:
      prepare_rccsd()          → reference, MO blocks, denominators
      run_rccsd()              → E_RCCSD
  elif post_hf == UCCSD:
      prepare_uccsd()          → UHF reference
      run_uccsd()              → E_UCCSD (small-system prototype)
  elif post_hf == RCCSDT:
      prepare_rccsdt()         → reference, MO blocks
      run_rccsdt()             → E_RCCSDT (backend-selected determinant or tensor solver)
  elif post_hf == UCCSDT:
      prepare_uccsdt()         → UHF reference
      run_uccsdt()             → E_UCCSDT (small-system prototype)
  elif post_hf == CASSCF:
      run_casscf()             → E_CASSCF, natural orbitals

  if gradient or geomopt or frequency:
      if driver == planck-dft:
          compute_analytic_ks_gradient() → _gradient (dft/ks_evaluator.cpp + dft_gradient.cpp)
      elif post_hf == RMP2:
          compute_rmp2_gradient()       → _gradient (mp2_gradient.cpp + two_electron_gradient.h)
      elif post_hf == UMP2:
          compute_ump2_gradient()       → _gradient (mp2_gradient.cpp + two_electron_gradient.h)
      elif reference == UHF:
          compute_uhf_gradient()        → _gradient (gradient.cpp)
      else:
          compute_rhf_gradient()        → _gradient (gradient.cpp)

  if geomopt:
      run_geomopt()            → optimized geometry (geomopt.cpp)
          each step: SCF → gradient → L-BFGS or BFGS update

  if frequency:
      if analytic Hessian applies (default under hessian auto for RHF/UHF/ROHF/RKS/UKS):
          compute_analytic_hessian() → _hessian (analytic_hessian.cpp)
      else:
          compute_hessian()          → _hessian (hessian.cpp, 2×3U displaced gradients)
      vibrational_analysis()         → _frequencies, _normal_modes, _zpe

  save_checkpoint()
```

---

## 28. Theory-to-Code Map

| Theory concept | Primary file(s) | Key function(s) |
|---|---|---|
| Data structures | `src/base/types.h` | `Calculator`, `Shell`, `Basis`, `ShellPair` |
| Input parsing | `src/io/io.cpp` | `parse_input` |
| Basis reading | `src/basis/gaussian.cpp` | `read_gbs_basis` |
| Shell pairs | `src/integrals/shellpair.cpp` | `build_shellpairs` |
| Overlap and kinetic | `src/integrals/os.cpp` | `_compute_1e`, `_compute_3d_overlap_kinetic` |
| Boys function | `src/lookup/` | table lookup and asymptotic expansion |
| Nuclear attraction | `src/integrals/os.cpp` | `_compute_nuclear_attraction` |
| ERI tensor | `src/integrals/os.cpp` | `_compute_2e`, `_contracted_eri` |
| Direct Fock build | `src/integrals/os.cpp` | `_compute_2e_fock`, `_compute_2e_fock_uhf` |
| Memory-direct fused Fock loop (all engines) | `src/integrals/fused_fock.h` | `fused_fock_build`, `fused_shell_groups` |
| Fused Fock orbit accumulation | `src/integrals/fock_accumulate.h` | `distinct_eri_orbit`, `fock_accumulate_rhf`, `fock_accumulate_uhf` |
| Symmetry-orbit dedup and skeleton helpers for the fused loop | `src/integrals/quartet_orbit.h` | `is_orbit_representative`, `skeleton_orbit_weight`, `density_has_symmetry`, `symmetrize_over_ops` |
| Block-kernel interface of the fused loop | `src/integrals/block_eri.h` | `BlockEriRequest`, `NoBlockKernel`, `ChainBlockKernel` |
| Closed-form shell kernels, total L ≤ 3 | `src/integrals/low_l_eri.h` | `low_l_shell_eri`, `ClosedFormBlockKernel` |
| HGP shell-quartet block kernel | `src/integrals/hgp_block_eri.h` | `HgpBlockKernel`, `hgp_block::vrr_lanes`, `hgp_block::hrr` |
| 2D Rys shell-quartet block kernel | `src/integrals/rys_block_eri.h` | `RysBlockKernel`, `rys_block::axis_table` |
| Auto engine's block-kernel chain | `src/integrals/auto_block_eri.h` | `auto_block_kernel` |
| Shell-quartet derivative block kernels | `src/integrals/hgp_deriv_block_eri.h`, `src/integrals/rys_deriv_block_eri.h`, `src/integrals/auto_deriv_block_eri.h` | `HgpDerivBlockKernel`, `RysDerivBlockKernel`, `auto_deriv_kernel` |
| Shared per-quartet scratch layout | `src/integrals/quartet_layout.h` | `SpatialQuartetLayout::configure`, `spatial_index` |
| MPI environment (rank, size, Allreduce) | `src/base/mpi_env.h` | `Mpi::rank`, `Mpi::size`, `Mpi::allreduce_inplace` |
| `planck-mpi` unified front end | `src/mpi/main.cpp` | rank-gated dispatch to `HartreeFock::Driver::run` / `DFT::Driver::run` |
| Python front end | `python/planck.py` | `planck.run` (drives the binaries' `--json` dump) |
| JSON results contract | `src/io/results_json.h` | machine-readable result schema |
| Rys quadrature | `src/integrals/rys.cpp` | `_rys_eri_primitive`, `_rys_contracted_eri` |
| Head-Gordon-Pople (HGP) ERI engine | `src/integrals/hgp.cpp` | `hgp_vrr`, `hgp_hrr_ab`, `hgp_hrr_cd`, `_contracted_eri_elem`, `_compute_2e`, `_compute_2e_fock`, `_compute_2e_fock_uhf` |
| HGP full-symmetry direct Fock | `src/symmetry/hgp_symm.cpp` | `_build_skeleton_eri_symm`, `_compute_2e_fock_symm`, `_compute_2e_fock_uhf_symm`, spherical-basis variants |
| Orthogonalizer | `src/scf/scf.cpp` | `build_orthogonalizer` |
| RHF SCF | `src/scf/scf.cpp` | `run_rhf` |
| UHF SCF | `src/scf/scf.cpp` | `run_uhf` |
| ROHF SCF | `src/scf/scf.cpp` | `run_rohf`, `_rohf_effective_fock`, `_reorder_rohf_orbitals` |
| DIIS | `src/base/types.h` | `DIISState::push`, `DIISState::extrapolate` |
| SOSCF (RHF/UHF augmented-Hessian orbital step) | `src/scf/scf.cpp`, `src/scf/aug_hessian.cpp`, `src/scf/orbital_rotation.cpp` | the SOSCF branch inside `run_rhf` / `run_uhf`, applying `OrbitalHessian` (`orbital_hessian.cpp`) and `SCF::solve_augmented_hessian` / `SCF::apply_orbital_rotation` (shared with CASSCF) |
| SOSCF (RKS/UKS analytic-`fxc` orbital step) | `src/dft/ks_scf.cpp`, `src/dft/ks_orbital_hessian.cpp` | the SOSCF branches inside the RKS/UKS SCF loops in `ks_scf.cpp`, composing `orbital_energy_difference_diagonal` + Coulomb/exchange response + precomputed `prepare_{rks,uks}_xc_kernel` (`kernel->apply`, `src/dft/analytic_hessian.cpp`) into `h_op` |
| Symmetry detection | `src/symmetry/symmetry.cpp` | `detectSymmetry` |
| SAO basis | `src/symmetry/mo_symmetry.cpp` | `build_sao_basis` |
| Integral symmetry ops | `src/symmetry/integral_symmetry.cpp` | `update_integral_symmetry` |
| AO→MO transform | `src/post_hf/integrals.cpp` | half-transformation functions |
| RMP2 energy | `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2.cpp` | `rmp2_kernel` (`mp2_rmp2.cpp`), `apply_rmp2_result` (`mp2.cpp`) |
| UMP2 energy | `src/post_hf/mp2_ump2.cpp`, `src/post_hf/mp2.cpp` | `ump2_kernel` (`mp2_ump2.cpp`), `apply_ump2_result` (`mp2.cpp`) |
| MP2 shared internals (ERI blocks, amplitudes) | `src/post_hf/mp2_internal.cpp` | `make_eris_rmp2`, `make_eris_ump2` |
| RI auxiliary-basis loader | `src/basis/rifit.cpp` | `read_ri_basis` |
| RI 2c / 3c integrals + metric factorization | `src/post_hf/ri/ri_eri.cpp` | `compute_2c_eri`, `compute_3c_eri`, `factorize_2c_metric`, `ensure_ri_metric_ready`, `ensure_ri_3c_ready` |
| RI fitted pair / MO factors | `src/post_hf/ri/ri_eri.cpp` | `build_ri_pair_factors`, `build_ri_mo_block`, `build_ri_3index_unpacked` |
| RI-backed AO→MO transform (CASSCF / FCI) | `src/post_hf/integrals.cpp` | `transform_eri_ri` |
| RI-JK Fock builder | `src/post_hf/ri/ri_eri.cpp` | `build_ri_j`, `build_ri_k`, `build_ri_fock_rhf`, `build_ri_fock_uhf`, `ri_exchange_terms`, `ensure_ri_pair_factors` |
| RI 3c/2c integrals as 4-center shell blocks | `src/post_hf/ri/ri_block.h`, `src/integrals/hgp_block_eri.h`, `src/integrals/hgp_deriv_block_eri.h` | `block::Layout`, `HgpBlockKernel`, `HgpDerivBlockKernel` (`allow_attenuated`) |
| RI derivative integrals (3c / 2c) | `src/post_hf/ri/ri_eri.cpp` | `compute_3c_eri_deriv`, `compute_2c_eri_deriv` |
| RI 2-particle density and gradient | `src/post_hf/ri/ri_eri.cpp` | `build_ri_gamma3_ov`, `build_ri_gamma3_from_pair_blocks`, `build_ri_two_electron_gradient`, `build_ri_imat_from_pair_blocks` |
| HF orbital Hessian (RHF/UHF, matrix-free; fitted only under `scf_ri_jk`) | `src/post_hf/orbital_hessian.cpp` | `OrbitalHessian::rhf` / `::uhf` over `SCF::two_electron_fock{,_uhf}` |
| RCCSD setup/solve | `src/post_hf/cc/ccsd.cpp` | `prepare_rccsd`, `run_rccsd` |
| UCCSD setup/solve | `src/post_hf/cc/ccsd.cpp` | `prepare_uccsd`, `run_uccsd` |
| Determinant-space CC backend | `src/post_hf/cc/determinant_space.cpp` | `build_rhf_spin_orbital_system`, `build_uhf_spin_orbital_system`, `solve_determinant_cc` |
| RCCSDT dispatch + backend selection | `src/post_hf/cc/ccsdt.cpp`, `src/post_hf/cc/tensor_backend.cpp` | `prepare_rccsdt`, `run_rccsdt`, `choose_rccsdt_backend` |
| RCCSDT tensor production | `src/post_hf/cc/tensor_backend.cpp`, `src/post_hf/cc/tensor_backend_state.cpp` | `prepare_tensor_rccsdt`, `run_tensor_rccsdt`, `build_tensor_cc_block_cache`, `allocate_dense_triples_workspace` |
| Tensor CC block cache | `src/post_hf/cc/tensor_backend_state.cpp` | `build_canonical_rhf_cc_reference`, `format_tensor_memory_summary` |
| UCCSDT prototype | `src/post_hf/cc/ccsdt.cpp` | `prepare_uccsdt`, `run_uccsdt` |
| RCCSDTQ generated tensor path | `src/post_hf/cc/rccgen.cpp`, `src/post_hf/cc/generated_arbitrary_runtime.cpp` | `run_rccgen`, `run_generated_arbitrary_order_iterations` |
| Generated RCC driver (`PostHF::RCCGEN`, ranks 2-6) | `src/post_hf/cc/rccgen.cpp` | `run_rccgen` |
| Generated UCC driver (`PostHF::UCCGEN`, ranks 2-6) | `src/post_hf/cc/uccgen.cpp` | `run_uccgen` |
| Generated-kernel registry (what the emitted TUs plug into) | `src/post_hf/cc/generated_kernel_registry.cpp` | `make_generated_*_kernels` |
| Arbitrary-order runtime (amplitudes, denominators, residual dispatch) | `src/post_hf/cc/generated_arbitrary_runtime.cpp`, `generated_arbitrary_prepare.cpp` | `run_generated_arbitrary_order_iterations` |
| The CC equation generator itself | `python/ccgen/` | see `docs/CCGEN_TEACHING_GUIDE.md` |
| CC denominators/DIIS | `src/post_hf/cc/amplitudes.cpp`, `src/post_hf/cc/diis.cpp` | `build_denominator_cache`, `AmplitudeDIIS` |
| CPHF Z-vector | `src/post_hf/rhf_response.cpp` | `solve_rhf_cphf` (GMRES over `OrbitalHessian`) |
| UHF CPHF Z-vector (matrix-free) | `src/post_hf/uhf_response.cpp` | `solve_uhf_cphf` (GMRES over `OrbitalHessian`) |
| RMP2 gradient | `src/post_hf/mp2_gradient.cpp` | `compute_rmp2_gradient` |
| Working-basis Fock build / MO lift | `src/scf/fock_build.cpp`, `src/basis/spherical.cpp` | `SCF::two_electron_fock{,_uhf}`, `BasisFunctions::mos_to_cartesian` |
| Restricted double-hybrid gradient | `src/dft/dh_pt2_gradient.cpp`, `src/dft/ks_evaluator.cpp` | `DHGradientDriverContract`; correction-only KS Z-vector, literal pair RHS/overlap, Eq. 33 assembly |
| Double-hybrid XC-II geometry response | `src/dft/dh_pt2_gradient.cpp`, `src/dft/dft_gradient.cpp` | `DHEq33CompleteXCIIGradient`; P-side, D-side, Becke partition, point translation |
| Unrestricted double-hybrid gradient | `src/dft/udh_driver.cpp`, `src/dft/udh_*.cpp` | `build_udh_gradient_correction`; `build_udh_pt2_stationary_contract`, `solve_udh_zvector`, `build_udh_overlap_density`, `build_udh_two_particle_density`, `make_udh_two_particle_source`, `build_dh_eq33_direct_non_xc_gradient`, `build_udh_{lda,gga}_complete_xc_ii_gradient` |
| UMP2 gradient intermediates | `src/post_hf/mp2_gradient.cpp` | `build_ump2_gradient_intermediates` (separable densities \(D^\sigma\) built once via `pair_half_density` / `back_transform_half_density` / `add_symmetrized`, shared with RMP2; 2e term through `two_electron_gradient`) |
| CI string generation | `src/post_hf/ci/strings.cpp` | `generate_strings`, `parity_between`, `select_active_orbitals` |
| CI determinant space + sigma | `src/post_hf/ci/ci.cpp` | `build_ci_space`, `apply_ci_hamiltonian`, `slater_condon_element` |
| CI solve (Davidson) | `src/post_hf/ci/ci.cpp` | `solve_ci`, `solve_ci_dense`, `build_ci_diagonal` |
| 1-RDM, 2-RDM | `src/post_hf/ci/rdm.cpp` | `compute_1rdm`, `compute_2rdm`, `compute_2rdm_bilinear` |
| FCI driver | `src/post_hf/fci.cpp` | `run_fci` |
| CASSCF / RASSCF macro-iteration | `src/post_hf/casscf/casscf.cpp` | `run_mcscf_loop` |
| CASSCF root tracking, SA helpers | `src/post_hf/casscf/casscf_driver_internal.cpp` | `build_weighted_root_orbital_gradient`, candidate-step assembly |
| Orbital gradient (generalized Fock) | `src/post_hf/casscf/orbital.cpp` | `compute_orbital_gradient`, `build_inactive_fock_mo`, `build_active_fock_mo`, `compute_Q_matrix` |
| Orbital Hessian action | `src/post_hf/casscf/orbital.cpp` | `hessian_action`, `fixed_ci_orbital_gradient` |
| Augmented-Hessian orbital step | `src/scf/aug_hessian.cpp`, `src/post_hf/casscf/aug-hessian-orbital.cpp` | `solve_augmented_hessian`, `solve_orbital_augmented_hessian_step` |
| SA coupled orbital/CI solve | `src/post_hf/casscf/response.cpp` | `solve_sa_coupled_orbital_ci_step` |
| RHF gradient | `src/gradient/gradient.cpp` | `compute_rhf_gradient` |
| UHF gradient | `src/gradient/gradient.cpp` | `compute_uhf_gradient` |
| ROHF gradient | `src/gradient/gradient.cpp` | `compute_rohf_gradient`, `build_rohf_energy_weighted_density` |
| UMP2 gradient | `src/post_hf/mp2_gradient.cpp` | `compute_ump2_gradient` |
| One-electron gradient (all references, DH Eq. 33) | `src/gradient/gradient.cpp`, `src/integrals/os.cpp` | `one_electron_gradient` (threaded, 64 fixed bins); `_compute_nuclear_deriv_C_xyz` |
| Derivative integrals (per component) | `src/integrals/os.cpp`, `src/integrals/hgp.cpp`, `src/gradient/gradient.cpp` | `_compute_1e_deriv_A`, `_compute_eri_deriv_elem`, `compute_eri_deriv_dispatch` |
| Two-electron gradient loop (SCF and MP2) | `src/gradient/two_electron_gradient.h` | `two_electron_gradient`; `detail::accumulate_block_eri_gradient` (Auto, shell quartets), `detail::accumulate_shell_pair_eri_gradient` (AO pairs), `detail::pair_permuted_gamma` |
| Converged SCF orbitals from the true Fock | `src/scf/scf.cpp`, `src/dft/ks_scf.cpp` | `diagonalize_fock` in `run_rhf`; final re-diagonalization in `run_uhf` and the RKS/UKS loops |
| L-BFGS optimizer | `src/opt/geomopt.cpp` | `run_geomopt` |
| Internal coordinates | `src/opt/intcoords.cpp` | Wilson B matrix |
| Transition-state search (P-RFO) | `src/opt/geomopt.cpp`, `src/hf_driver.cpp`, `src/dft/driver.cpp` | `run_tsopt`, `bofill_update`, `internal_displacement_basis`; `run_transition_state` in each driver |
| Semi-numerical Hessian | `src/freq/hessian.cpp` | `compute_hessian` |
| Full-group Cartesian operations \(\mathbf D_R\) | `src/symmetry/vibrational_symmetry.cpp` | `cartesian_symmetry_operations` |
| Rank-local compute layer (Hessian displacements over MPI) | `src/base/mpi_env.h` | `Mpi::comm`, `Mpi::ScopedLocal` |
| Vibrational analysis | `src/freq/hessian.cpp` | `vibrational_analysis` |
| Vibrational symmetry | `src/symmetry/vibrational_symmetry.cpp` | mode irrep assignment |
| Checkpoint I/O | `src/io/checkpoint.cpp` | `HartreeFock::Checkpoint::save`, `HartreeFock::Checkpoint::load` |
| Cross-basis projection | `src/io/checkpoint.cpp` | Löwdin SVD projection |
| Molecular grid | `src/dft/base/grid.h` | `MakeMolecularGrid`, `MakeAtomicGrid` |
| AO evaluation on grid | `src/dft/ao_grid.h` | `AOGridEvaluation` |
| Density on grid | `src/dft/xc_grid.cpp` | `evaluate_density_on_grid` |
| XC evaluation (libxc) | `src/dft/xc_grid.cpp` | `evaluate_xc_on_grid` |
| XC matrix assembly | `src/dft/ks_matrix.cpp` | `assemble_xc_matrix` |
| KS potential matrices | `src/dft/ks_matrix.cpp` | `combine_ks_potential` |
| KS-DFT driver | `src/dft/driver.cpp` | `DFT::Driver::run` |
| D3 dispersion (simple-dftd3) | `src/dft/dispersion.cpp` | `DFT::Dispersion::compute`, `parameter_set_name` |
| TD-DFT / linear response | `src/dft/tddft.cpp`, `src/dft/report.cpp` | `run_linear_response`, `print_linear_response_report` |
| C-PCM cavity + influence matrix | `src/solvation/pcm.cpp` | `build_pcm_state`, `pcm_influence_matrix` |
| C-PCM reaction-field operator | `src/solvation/pcm.cpp` | `evaluate_pcm_reaction_field` |
| C-PCM analytic gradient | `src/gradient/gradient.cpp`, `src/solvation/pcm.cpp` | `Gradient::pcm_gradient`, `pcm_grad_{nuc,qv,solver}` |
| External-charge AO matrices (PCM unit potentials) | `src/integrals/os.cpp` | `_compute_external_charge_attraction` |
| PCM input parsing + solvent table | `src/io/io.cpp` | `_parse_pcm`, `dielectric_from_solvent_name` |
| Ghost atoms (BSSE) | `src/base/types.h` | `Molecule::is_ghost`, `nuclear_charge`, `total_nuclear_charge` |
| ECP parsing and storage | `src/basis/gbs_parser.cpp`, `src/basis/gaussian.cpp`, `src/base/types.h` | `read_gbs`, `make_ecp_potential`, `Basis::_ecps`, `Calculator::sync_ecp_core_electrons` |
| ECP integrals (libecpint) | `src/integrals/ecp.cpp` | `HartreeFock::ECP::_compute_ecp`, `describe_ecps` |
| One-electron potential for H_core | `src/integrals/base.h` | `_compute_potential` (V_ne + U_ECP) |
| Counterpoise driver | `src/bsse/counterpoise.cpp` | `run_counterpoise(parent, run_sub)` (the method's single point passed in) |
| Ghost / `%begin_bsse` parsing | `src/io/io.cpp` | `parse_atom_token`, `_parse_bsse` |
| Mulliken population analysis | `src/populations/mulliken.cpp`, `src/populations/population_detail.h` | `mulliken_population_analysis`, `detail::gross_ao_population` |
| Löwdin population analysis | `src/populations/lodwin.cpp`, `src/populations/population_detail.h` | `lowdin_population_analysis`, `detail::symmetric_overlap_sqrt` |
| Mayer bond orders | `src/populations/bond-order.cpp` | `mayer_bond_order_analysis` |
| Dipole / quadrupole AO integrals | `src/integrals/multipole.cpp` | `os_1d_moments`, `_compute_multipole_matrices` |
| Multipole moments (traceless) | `src/integrals/multipole.cpp` | `_compute_multipole_moments` |
| Uniform electric field in H_core / nuclear energy | `src/integrals/base.h`, `src/base/types.h` | `_compute_potential`, `_compute_nuclear_repulsion`, `Molecule::symmetry_blocker` |
| Static and dynamic polarizability (assembly, CPHF, α(ω)) | `src/populations/polarizability.cpp` | `polarizability_from_response`, `compute_scf_polarizability`, `frequency_response_solver`, `rohf_polarizability` |
| ROHF (A + B), (A − B) and dynamic metric | `src/post_hf/orbital_hessian.cpp` | `OrbitalHessian::rohf`, `apply_rohf_pair`, `metric` |
| Polarizability (CPKS), KS orbital Hessian | `src/dft/ks_response.cpp` | `compute_ks_polarizability`, `build_spin_conserving_ks_hessian` |
| (A + B) and (A − B) in one pass for dynamic response | `src/post_hf/orbital_hessian.cpp`, `src/dft/ks_orbital_hessian.cpp`, `src/scf/fock_build.cpp` | `OrbitalHessian::apply_pair`, `build_uks_orbital_hessian_pair_op`, `SCF::fock_batch` |
| IR intensities, Raman activities and cross-sections | `src/freq/hessian.cpp` | `compute_hessian` (property columns), `vibrational_properties`, `vibrational_intensities`, `log_vibrational_spectrum` |
| Batched Fock build (several densities, one integral pass) | `src/integrals/fock_accumulate.h`, `src/integrals/fused_fock.h`, `src/integrals/base.h`, `src/scf/fock_build.cpp` | `FockChannel`, `channel_accumulate`, `_compute_2e_fock_batch`, `SCF::fock_batch` |
| Block response solve | `src/base/response_gmres.h`, `src/post_hf/orbital_hessian.cpp`, `src/populations/polarizability.cpp` | `gmres_batch`, `OrbitalHessian::apply`, `static_response_solver` |
| Batched KS response operator and f_xc kernel | `src/dft/ks_orbital_hessian.cpp`, `src/dft/analytic_hessian.cpp` | `build_uks_orbital_hessian_batch_op`, `UKSXCKernel::apply_batch` |
| Analytic RHF Hessian: response, assembly, driver entry | `src/freq/analytic_hessian.cpp` | `solve_nuclear_response`, `analytic_rhf_hessian`, `nuclear_repulsion_hessian`, `compute_analytic_hessian` |
| Analytic Hessian explicit terms and derivative Fock matrices | `src/integrals/os.cpp`, `src/integrals/hgp_deriv2_block_eri.h` | `_compute_1e_first_derivatives`, `_compute_1e_hessian`, `_compute_eri_hessian`, `HgpDeriv2BlockKernel`, `_compute_derivative_fock` |
| RMP2 natural orbitals | `src/post_hf/mp2.cpp`, `src/post_hf/mp2_rmp2.cpp` | `rmp2_make_natural_orbitals`, `rmp2_make_rdm1` |
| AO symmetry representation | `src/symmetry/mo_symmetry.cpp` | `build_ao_transform`, `sop_to_matrix`, `angular_coeff` |
| MO irrep labels | `src/symmetry/mo_symmetry.cpp` | `assign_mo_symmetry` |
| Full point-group AO operations \(\mathbf O_R\) | `src/symmetry/group_operations.cpp` | `build_group_operations` |
| Skeleton\(\to\)Fock symmetrization | `src/symmetry/fock_symmetrization.cpp` | `symmetrize_matrix` |
| Full-symmetry direct Fock (petite list) | `src/symmetry/{os_symm,rys_symm}.cpp` | `_compute_2e_fock_symm`, `skeleton_eri.h` |
| Full-symmetry direct Fock, spherical basis | `src/symmetry/{os_symm,rys_symm}.cpp` | `_compute_2e_fock_symm_spherical`, `spherical_fock_*_from_skeleton` (`skeleton_eri.h`) |

---

## 29. Current Implementation Status

| Feature | Status |
|---|---|
| RHF and UHF SCF | Complete |
| ROHF SCF | Complete (Guest–Saunders effective Fock with SAD guess). FCI, CASSCF, RASSCF, and semicanonical ROMP2 energies and analytic gradients run from an ROHF reference; analytic ROHF gradients / geomopt / frequencies are supported (Cartesian and spherical). ROHF internal stability analysis and following run on the ROHF orbital Hessian. So do the static and dynamic polarizability, the analytic Hessian with IR (`hessian auto`) and SOSCF. ROMP2 gradients take frozen core and frozen virtuals. ROHF-CC runs as determinant-space `uccsd` and on the generated UCC kernels (`uccsd_gen` … `uccsdtqph_gen`, Λ, the 1-RDM, and `uccsd(t)` on semicanonical orbitals; see "Open-Shell CC on an ROHF Reference"). ROHF PCM is not yet supported |
| Obara-Saika 1e and 2e integrals | Complete |
| Rys quadrature ERIs | Complete |
| Head-Gordon-Pople (HGP) ERI engine | Complete (VRR-inside / HRR-outside factorization; Cartesian and full-symmetry direct-Fock variants in `src/symmetry/hgp_symm.cpp`) |
| Conventional and direct SCF | Complete |
| Schwarz screening | Complete |
| DIIS acceleration | Complete |
| SOSCF (RHF/UHF/ROHF, augmented-Hessian orbital step) | Complete. Runs as a transient window (default 3 iterations, `scf_soscf_cycles`) that hands back to DIIS; trigger by fixed iteration (`scf_soscf_start`) or DIIS-error threshold (`scf_soscf_diis_tol`/`scf_soscf_min_iter`). Reuses the CASSCF augmented-Hessian solver and applies the matrix-free RHF/UHF/ROHF orbital Hessian (`OrbitalHessian`) that the MP2 Z-vector uses (UHF: per-spin Cayley step; ROHF: one common-orbital step over its three blocks). Off by default. SAO and PCM not yet covered; UHF and an active level shift are mutually exclusive |
| SOSCF (RKS/UKS, analytic-`fxc` orbital step) | Complete for LDA, GGA, meta-GGA, global hybrids (B3LYP, PBE0) and range-separated hybrids (HSE06). Same transient-window machinery. The KS orbital Hessian has no single matrix: `h_op` = orbital-energy diagonal + Coulomb response on the trial density + (hybrids) a direct exact-exchange response + a cached analytic XC second-derivative contraction (`prepare_{rks,uks}_xc_kernel` once per macro-step, `kernel->apply` per GMRES step), wired through libxc's `xc_{lda,gga,mgga}_fxc`. PCM and SAO blocking print a warning and fall back to DIIS. Off by default |
| Level shifting | Complete |
| Point group detection and SAO blocking | Complete |
| MO irrep labeling | Complete |
| Full point-group ERI reduction (direct SCF, RHF/UHF) | Complete (Cartesian and spherical-harmonic basis; petite list + skeleton-Fock symmetrization; OpenMP + Schwarz screened; metric-correct spherical \(\mathbf O_R\); validated through \(d\)-shells, C2v→C3v→Td) |
| Memory-direct fused Fock build | Complete (one shared quartet loop for OS / HGP / Rys / Auto; contracts each canonical quartet straight into \(\mathbf F\), so no \(n_b^4\) tensor is ever allocated; block-level Schwarz and density-weighted prescreen, with the SCF building incrementally from \(\Delta\mathbf P\); handles integral symmetry natively; OpenMP over a fixed partition of the work into 64 bins, scheduled dynamically and summed in fixed order, so it is bitwise thread-count-invariant) |
| MPI-distributed direct SCF (`planck-mpi`) | Complete (bra-triangle stripe over the fused Fock loop, one \(n_b^2\) Allreduce per iteration; unified front end dispatching to both HF and DFT; bitwise-identical to the serial build, gated by `water_rhf_mpi_smoke` and `water_dft_mpi_smoke`). Build with `-DBUILD_MPI=ON` |
| BLAS for Eigen's matrix products (`PLANCK_EIGEN_BLAS`) | Complete, on by default: BLAS/LAPACK are required (Accelerate on macOS, OpenMP OpenBLAS on Linux) and `EIGEN_USE_BLAS` sends every large Eigen product to `dgemm`. RI-JK SCF 1.6×, CCSD iterations 1.4× on Accelerate, energies equal to every printed digit; `OFF` builds the pure-Eigen reference (`docs/ERI_FOCK_BLAS_SCOPE.md` B1) |
| Python front end | Complete (`python/planck.py`; drives either binary and returns a results dict parsed from the binary's own `--json` dump, not from scraping the log) |
| RMP2 and UMP2 energy | Complete |
| RI-MP2 / DF-MP2 energy (RHF and UHF references) | Complete (auxiliary basis, 2c metric with linear-dependence filtering, packed 3c tensor, fitted \(ov\) factors). Enable with `mp2_use_ri`; auxiliary basis via `mp2_ri_basis` |
| RI-JK SCF (`scf_ri_jk`) | Complete for HF (RHF/UHF/ROHF) and pure, global-hybrid and range-separated KS (RKS/UKS): energies, SOSCF, stability, analytic gradients, geometry optimization and frequencies, Cartesian and spherical, equal to PySCF density fitting (`docs/RI_JK_ROUTINE.md`; range-separated gradients within 3e-9 of PySCF and to 4e-10 of their own energy FD). 3c/2c integrals on the HGP block kernels (`docs/RI_KERNEL_PERFORMANCE.md`). TDDFT, PCM and counterpoise refused by name |
| RI-routed CASSCF and FCI | Complete (the active-space transform routes through `transform_eri_ri` under `mp2_use_ri`; PySCF DF-CASSCF and DF-FCI gated to \(\sim10^{-9}\) Eh) |
| RI-consistent analytic MP2 gradient (RMP2 and UMP2) | Complete (3-center and 2-center derivative integrals, fitted 3-index 2-particle density \(\Gamma^3\), RI Lagrangian; the CPHF Hessian and relaxed-density \(V_{\text{eff}}\) use the exact SCF operator, since they differentiate the exact SCF). Matches its own energy FD to 1.1–1.5\(\times10^{-7}\) Ha/Bohr on water 6-31G*/cc-pVDZ-RIFIT, Cartesian and spherical (gates at 3\(\times10^{-7}\)) |
| RI-MP2 geometry optimization (RHF and UHF references) | Complete |
| RMP2 / UMP2 frequencies (dense) | Complete, Cartesian and spherical (semi-numerical Hessian of the analytic MP2 gradient; PySCF-gated by `water_radical_cation_ump2_freq_sto3g` and `water_rmp2_spherical_freq_631gd`) |
| RI-MP2 frequencies (RHF and UHF references) | Complete (semi-numerical Hessian of the RI-MP2 gradient; gated by `water_ri_rmp2_freq_sto3g` and `water_radical_cation_ri_ump2_freq_sto3g` against a PySCF Hessian built from FD of the RI-MP2 energy) |
| RCCSD single-point energy | Complete |
| UCCSD single-point energy | Teaching-oriented small-system determinant-space prototype |
| RCCSDT single-point energy | Determinant prototype for tiny systems plus tensor production/optimized entry points for larger restricted references; size-based default selected by `choose_rccsdt_backend`, optional override via `rccsdt_backend` in `%begin_scf` |
| UCCSDT single-point energy | Teaching-oriented small-system determinant-space prototype |
| RCCSDTQ single-point energy | Generated restricted tensor kernels when built with CCSDTQ support |
| Generated arbitrary-order RCC (ranks 2-6) | Complete. One enum value (`RCCGEN`) carrying the rank separately, so the ceiling is `PLANCK_CC_MAXORDER` alone. `ccsdt_gen` needs `-DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON`; gated by `lih_rccsdt_generated_sto3g`, `ch4_rccsdt_generated_sto3g`, `be_rccsdtq_sto3g` |
| Generated arbitrary-order UCC (ranks 2-6) | Complete behind `-DPLANCK_CC_UCC=ON` (default off: the UCC translation units roughly triple generated-kernel compile time). `uccsd_gen` == hand-written UCCSD exactly; `uccsdtq` == in-tree FCI to all ten digits on open-shell B/STO-3G. Gated by `b_ucc{2,3,4}_sto3g`, which skip cleanly in a default build |
| ccgen dressed-operator kernels | Complete for the `derived` route (`-DPLANCK_CC_DRESS_OPERATORS=ON`), measured ~3.5× faster solves. The `recognized` route is retired and produces wrong kernels |
| OpenMP-threaded CC kernels | Complete, **on by default** via CMake `PLANCK_CC_OMP_COLLAPSE=3` (which passes `CCGEN_OMP_COLLAPSE=3` to `ccgen`; set `0` for unthreaded). 3.22× at 4 threads with energies bitwise identical across thread counts. CC was the last hot path in Planck with no threading |
| Analytic RHF gradient | Complete |
| Analytic UHF gradient | Complete |
| Analytic ROHF gradient | Complete (Cartesian and spherical; `W = P^α F^α P^α + P^β F^β P^β`, no Z-vector — SCF is variational) |
| Analytic RMP2 gradient (Z-vector) | Complete |
| Frozen-core MP2 gradients (RMP2, UMP2, RI-MP2) | Complete, Cartesian and spherical, with frozen virtuals too (`mp2_frozen` as a count or an orbital list): the frozen–active blocks of the relaxed density, and the response over the full orbital space. PySCF-gated to \(\le 3.4\times10^{-9}\) Ha/Bohr; RI-MP2 within 3\(\times10^{-8}\) of five-point FD. The double-hybrid gradients take `mp2_frozen` the same way: amplitudes embedded in the full KS frame plus the frozen–active blocks (`docs/DH_GRADIENT_EXTENSIONS_SCOPE.md` step 2) |
| Analytic UMP2 gradient | Complete |
| RHF/UHF wavefunction stability analysis | Complete (RHF real/complex singlet and external triplet; UHF internal real \(\mathbf A + \mathbf B\) plus diagonal-approximation GHF external; optional `stability_follow` with an adaptive step) |
| FCI (full MO space, RHF/ROHF references) | Complete (dense at or below 500 determinants, otherwise Davidson with a threaded, thread-count-invariant sigma build) |
| FCIQMC (`correlation fciqmc`) | Complete (shift and projected estimators with blocked error bars, initiator option, fixed-seed reproducibility; reproduces exact FCI on N2/STO-3G, gated by `n2_fciqmc_sto3g`) |
| CASSCF / RASSCF | Complete for energies (RHF or ROHF reference, SA-CASSCF included). Single-state CASSCF with exact integrals also supports analytic gradients, geometry optimization, frequencies, and imaginary-mode following (Cartesian and spherical, with ECPs; runs without symmetry and stops if CASSCF jumps to a different solution). State-averaged, RASSCF, and RI-CASSCF derivatives are refused |
| Geometry optimization (RHF/UHF/ROHF/RMP2/UMP2/RI-MP2/single-state CASSCF) | Complete (Cartesian L-BFGS and redundant IC-BFGS, Cartesian and spherical) |
| Transition-state search (`calculation tsopt`, P-RFO with Bofill updates) & IRC (`calculation irc`, `tsirc`) | Complete in both binaries for every method with an analytic gradient (Section 20): the method's Hessian at the start, then a frequency check that refuses anything but one imaginary mode, plus intrinsic reaction coordinate following (`src/opt/irc.cpp`). Equal to PySCF + geomeTRIC on HCN ⇌ HNC and a C1 1,3-H shift (RHF and B3LYP). PCM and constraints refused by name |
| Semi-numerical Hessian | Complete. Every displaced SCF starts from the reference density; only symmetry-unique atoms are displaced (image columns from \(\mathbf H_{:,b} = \mathbf D_R \mathbf H_{:,a}\mathbf R^T\), full point group); under `planck-mpi` the displacements are split across ranks, bitwise equal to serial (Section 21) |
| Finite electric field (`electric_field`) | Complete for single-point energies in both binaries; symmetry off; \(-\partial E/\partial F\) gated against the analytic dipole for RHF/UHF/RKS/UKS. No field gradients; post-HF energies in a field read the same H_core but are not gated |
| Static dipole polarizability (`polarizability`) | Complete for RHF/UHF (CPHF) and RKS/UKS (CPKS: LDA, GGA, global and range-separated hybrids), Cartesian and spherical; equal to `pyscf-properties` to every printed digit (KS on the same grid). Static ROHF on the ROHF orbital Hessian, equal to a finite field of PySCF's ROHF dipole to ≤ 3.1e-7 a.u. and to Hettema and Wormer's published values. PCM and double hybrids refused (Section 25) |
| IR intensities and Raman activities | Complete for HF and KS frequency runs (IR always; Raman with `raman .true.`), RHF/UHF/RKS/UKS, Cartesian and spherical, with symmetry and MPI; equal to the same analysis from PySCF quantities to ≤ 5e-5 km/mol and ≤ 1.4e-5 Å⁴/amu (Section 21, `docs/IR_RAMAN_SPECTRA.md`). ROHF Raman, static and dynamic, on the semi-numerical Hessian (Section 25, "The Dynamic ROHF Response"). No IR for correlated gradients |
| Dynamic polarizability α(ω) and Raman at a laser wavelength | Complete: `laser_wavelength` with `polarizability` or `raman`, the (A + B)/(A − B) response pair (HF, pure, hybrid, range-separated, RI-JK; RHF/UHF/RKS/UKS, Cartesian and spherical), Stokes cross-sections; equal to `pyscf-properties` `polarizability_with_freq` to 1e-8 (Sections 21, 25). ROHF dynamic α on the ROHF (A − B) and metric, equal to an independent prototype, a determinant-space response and (through the prototype) Hettema and Wormer's moments; ROHF Raman, static and at a laser wavelength, on the semi-numerical Hessian |
| Harmonic vibrational analysis | Complete |
| Analytic RHF and RI-JK Hessian | The default for closed-shell RHF and RHF RI-JK frequency runs (`hessian auto`), Cartesian or spherical, with ECPs, symmetry and MPI; every element equals PySCF `hessian.RHF` / `df.hessian.rhf` to ≤ 8e-10 / 3.2e-9 Ha/Bohr² (Section 21, `docs/ANALYTIC_HESSIAN.md`, `docs/RI_JK_HESSIAN.md`). IR intensities and both static and dynamic (laser-wavelength) Raman activities from analytic dipole and polarizability derivatives (`docs/ANALYTIC_PROPERTY_DERIVATIVES.md`, `docs/ANALYTIC_DYNAMIC_RAMAN.md`). 6.7× faster than semi-numerical on 18-atom cyclohexane, 6.3× at equal MPI ranks. UHF, RKS and UKS run on the same route per spin, and ROHF on its own assembly (`docs/ROHF_ANALYTIC_HESSIAN.md`), all with IR. PCM, correlated methods and Raman outside RHF fall back to the semi-numerical Hessian |
| Checkpoint save/restart | Complete |
| CC amplitude checkpoint (`.ccamp` sidecar) | Complete for generated RCC (ranks 3-6), generated UCC, and hand-written RCCSD (projected to the spatial layout); a later run warm-starts from it, including across ranks |
| Cross-basis density projection | Complete |
| Kohn-Sham DFT (RKS/UKS) | Complete |
| LDA XC functionals (Slater, VWN5) | Complete |
| GGA XC functionals (B88, PBE, PW91 exchange; LYP, P86, PBE, PW91 correlation) | Complete |
| Arbitrary libxc functionals via integer ID or libxc name | Complete within the currently supported single-point KS subset; unsupported workflow/family combinations still error explicitly |
| Molecular grid (Treutler-Ahlrichs + Lebedev + Becke) | Complete |
| Analytic KS-DFT gradient (RKS/UKS, LDA/GGA/global hybrid, range-separated hybrid) | Complete |
| TD-DFT / linear response (RKS singlet/triplet, UKS spin-conserving, Casida/TDA, semilocal XC kernels) | Complete, including global-hybrid and erf range-separated exact exchange (B3LYP, HSE06, CAM-B3LYP, wB97X; PySCF-gated to 4e-4 eV per root). Yukawa/Gaussian screened-exchange functionals are rejected for TDDFT |
| DFT geometry optimization / gradients | Complete within the functional-specific workflow restrictions; for double hybrids see the three DH rows below |
| D3 dispersion (`d3bj`, `d3zero`, `-atm` variants) | Complete for `planck-dft`: energy, analytic gradient, geomopt, frequencies, and the KS half of DH gradients, through simple-dftd3 (needs a Fortran compiler, `PLANCK_WITH_DFTD3`). PySCF-gated: D3 energies to every printed digit, totals ≤ 3e-11 Eh, gradient ≤ 8.2e-10 Ha/Bohr. HF-D3 and modified damping are not implemented |
| D4 dispersion (`d4`) | Complete for `planck-dft` through dftd4 v4.3.1 (EEQ charges for the total charge, ATM on), at the same call sites as D3, so every KS workflow. D4 term equal to the dftd4 program to all 14 printed digits, gradient within 7.2e-11 Ha/Bohr (`docs/DISPERSION_D4.md`). Needs BLAS/LAPACK, now required by every Planck build |
| Global hybrid XC functionals (B3LYP, PBE0, compatible libxc IDs) | Complete |
| Range-separated hybrid XC functionals (for example HSE06) | Complete for single-point, gradient, geometry optimization, frequency, and geomopt+frequency workflows |
| Meta-GGA XC functionals (r2SCAN, TPSS, M06-L, M06-2X, M11, r2SCAN0, TPSSh; any τ-dependent libxc entry) | Complete: RKS/UKS single points, TDDFT, SOSCF, stability, polarizability, IR and Raman, Cartesian and spherical, symmetry and MPI, equal to PySCF on the same grid. Analytic gradients, geometry optimization and frequencies on `grid ultrafine` only. Laplacian-dependent functionals and meta-GGA double hybrids refused by name |
| VV10 nonlocal correlation (ωB97M-V, B97M-V, ωB97X-V) | Complete for RKS/UKS single points, analytic gradients, geometry optimization, frequencies, TDDFT, SOSCF, stability, and polarizability. SCF/gradients run on PySCF's `nlcgrids` default (level 3); response workflows use the physics-conserving fp64 octree/tiled `VV10Kernel` on a consistent coarse grid (level 1 for TDDFT/stability/polarizability, level 0 for SOSCF; `docs/VV10_RESPONSE_SCOPE.md` Part B). Energies match PySCF to every printed digit, gradients to ≤ 1.5e-9 Ha/Bohr, and water TDDFT singlets/triplets to ≤ 0.0017 meV against PySCF `exclude_nlc = False` |
| Double-hybrid XC functionals (for example B2PLYP) | Single-point energies for RKS and UKS; derivative workflows per the next two rows |
| Restricted global-double-hybrid analytic gradient | Complete for Cartesian and spherical AOs, conventional and RI integrals (`mp2_use_ri`/`scf_ri_jk`), all-active and frozen-core (`mp2_frozen`), and LDA/GGA XC-II: `gradient`, `geomopt`, `tsopt`, `irc`/`tsirc`, `frequency` (central differences of analytic gradients), and `geomoptfreq`. Water and C1 H2O2 B2PLYP/STO-3G energy-FD validated at two steps (Section 15). Range separation, solvent response, and DH response (TDDFT) workflows remain excluded |
| UKS global-double-hybrid analytic gradient, geomopt and frequencies | Complete for Cartesian and spherical AOs, conventional and RI integrals (`mp2_use_ri`/`scf_ri_jk`), and all-active or frozen-core (`mp2_frozen`) UMP2 (requiring stored T2, zero PT2 level shift, and no solvent) on the qualified grid `grid_policy g4-3-v4` + `grid_radial_points 135` with no angular override; supports `gradient`, `geomopt`, `tsopt`, `irc`/`tsirc`, `freq`, and `optfreq` |
| Range-separated double hybrids (for example \(\omega\)B2PLYP) | Complete for single-point energies |
| Spherical harmonic basis | Complete for `hartree-fock` (real-spherical AO basis via fixed cart→sph transform; SCF, SAO blocking + MO irreps, full point-group ERI reduction, post-HF, RHF/UHF/ROHF gradients, geomopt and frequencies, PCM). `planck-dft` runs spherical RKS/UKS single points, gradients, geomopt, frequencies, TDDFT, SOSCF, stability, checkpoint restart and PCM (`docs/SPHERICAL_DFT.md`). Dense and RI RMP2/UMP2 gradients, geometry optimization and frequencies run spherical too (Section 15), and so do global double-hybrid gradients (RKS and UKS: MOs and densities lifted to Cartesian AOs at the gradient boundary, `docs/DH_GRADIENT_EXTENSIONS_SCOPE.md`) |
| C-PCM solvation (RHF/UHF/RKS/UKS, Cartesian and spherical) | Complete: energies, analytic gradients, geometry optimization and frequencies (imaginary-mode following rejected) |
| ESP-derived charges (CHELPG, RESP) | Complete for HF and DFT, optionally including the PCM reaction field |
| PCM coupling to post-HF (MP2, CC, CASSCF) | Not implemented |
| Ghost atoms (basis-only centers; `Gh()`/`@`/`:` syntax) | Complete |
| Effective core potentials (def2, Rb onward) | Complete via libecpint v1.1.0 across HF, post-HF (MP2, CC, CASSCF), DFT, TDDFT, analytic gradients, geometry optimization, frequencies, checkpoints (ECP core counts added in version 8; current format version 9 adds natural orbitals), and FCIDUMP (valence-only Hamiltonian). PySCF-gated on HI, AgCl, PdCO, AuH·H2O, ZnCl2 to ≤ 1e-9 Eh |
| Counterpoise / BSSE correction (two-fragment dimer energies) | Complete for HF, MP2, coupled cluster and FCI (RHF/UHF/ROHF references) and RKS/UKS including double hybrids, Cartesian and spherical. Frozen core per fragment (`frozen a b`); SCF and correlation parts of BSSE and the interaction reported and written to `--json`. PySCF-gated with Planck's basis files to 2e-9 Eh (1e-8 for CCSD(T)); one driver, Section 24. CASSCF, RASSCF, FCIQMC, RI and FCIDUMP refused by name |
| BSSE with PCM / N-body / gradients | Not implemented (counterpoise with PCM is refused by name) |

---

## 30. How to Study This Codebase

Recommended reading order for the HF/post-HF pipeline:

1. `src/base/types.h` — understand every struct before reading any algorithm
2. `src/driver.cpp` and `src/hf_driver.cpp` — the control flow map for one complete HF/post-HF calculation (`src/driver.h` declares `HartreeFock::Driver::run`, called by `hartree-fock` and by `planck-mpi` for non-DFT runs; `planck-dft` and MPI DFT runs call `DFT::Driver::run` in `src/dft/driver.cpp`)
3. `src/io/io.cpp` — how input files become a Calculator
4. `src/integrals/os.cpp` — the Obara-Saika integral engine top to bottom
5. `src/scf/scf.cpp` — the SCF iteration in detail
6. `src/gradient/gradient.cpp` — how analytic gradients are assembled
7. `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2_ump2.cpp`, and `src/post_hf/integrals.cpp` — MP2 energy. `src/post_hf/mp2_internal.cpp` holds the shared ERI-block and amplitude machinery both spin cases use
8. `src/post_hf/cc/` — RCCSD, the tensor RCCSDT backend, and the determinant-space restricted/unrestricted CC teaching prototypes. **Read the hand-written solvers before the generated ones**: `ccsd.cpp` shows what a CC residual *is*, which the emitted kernels assume you already know
9. `src/post_hf/ci/` — the shared CI engine: `strings.cpp` (determinant enumeration), `ci.cpp` (sigma build and Davidson), `rdm.cpp` (1- and 2-RDMs). Read this before CASSCF; both FCI and CASSCF consume it
10. `src/post_hf/fci.cpp` — the CI engine at its simplest, with no orbital optimization on top
11. `src/post_hf/casscf/` — the most complex module. `casscf.cpp` is the macro-iteration driver; `orbital.cpp` the orbital gradient and Hessian action; `response.cpp` the state-averaged coupled solve; `aug-hessian*.cpp` the augmented-Hessian step
12. `src/opt/geomopt.cpp` — L-BFGS and internal coordinate optimization
13. `src/freq/hessian.cpp` — finite-difference Hessian and normal modes

Recommended reading order for the **generated** CC layer (read after item 8, and
after `docs/CCGEN_TEACHING_GUIDE.md` for the Python side):

- `src/post_hf/cc/rccgen.cpp` / `uccgen.cpp` — the drivers the `ccsdt_gen`/`uccsdt_gen`
  keywords reach. Start here: they are small, and they show what the generated
  path needs that the hand-written one does not
- `src/post_hf/cc/generated_kernel_registry.cpp` — the seam. This is where the
  emitted translation units are `#include`d into the build; reading it explains
  why `grep`ping `src/` for a quadruples residual finds nothing
- `src/post_hf/cc/generated_arbitrary_runtime.cpp` — the solver loop the
  generated residuals plug into (amplitudes, denominators, DIIS, per-rank
  dispatch)
- `build/generated/cc/ccsdt_arbitrary_planck_generated.cpp` — **read the emitted
  code itself**, after a build. It is the most direct way to see what the
  symbolic layer produces: one `_partN` function per chunk of terms, a
  `<kernel>_ops` struct of pre-built intermediates, and one loop nest per term

Recommended reading order for the KS-DFT pipeline (read after items 1–5 above):

14. `src/dft/base/radial.h` — Treutler-Ahlrichs M4 radial grid
15. `src/base/angular.h` — Lebedev angular quadrature
16. `src/dft/base/grid.h` — Becke partitioning, pruning, molecular grid assembly
17. `src/dft/ao_grid.h` — AO and gradient evaluation at grid points
18. `src/dft/xc_grid.cpp` — density, XC energy and potentials on the grid
19. `src/dft/ks_matrix.cpp` — \(V^{xc}_{\mu\nu}\) and full KS potential matrices
20. `src/dft/dft_gradient.cpp` — analytic KS gradient assembly, including moving-grid response
21. `src/dft/ks_scf.cpp` and `src/dft/driver.cpp` — the KS-DFT SCF loop end to end and workflow dispatch

Recommended reading order for the density-fitting (RI) and HPC layers. These are
orthogonal to the method chapters above — they change how the two-electron
integrals are assembled and distributed, not what is computed from them, so read
them once the conventional path makes sense:

22. `src/basis/rifit.cpp` — loading the auxiliary basis
23. `src/post_hf/ri/ri_eri.cpp` — the whole RI subsystem in one file: 2c/3c integrals, metric factorization, fitted pair factors, the JK builder, and the derivative/gradient machinery. Read it against [§13](#resolution-of-the-identity-mp2-ri-mp2--df-mp2)
24. `src/integrals/fock_accumulate.h` — how one canonical quartet is contracted straight into the Fock matrix. The header comment explains why there are no degeneracy factors; this is the subtlest reasoning in the integral layer
25. `src/integrals/fused_fock.h` — the shared memory-direct Fock loop that all four engines route through, including the OpenMP reduction and the MPI stripe
26. `src/base/mpi_env.h` and `src/mpi/main.cpp` — the entire MPI surface, which is deliberately tiny

This order follows the dependency graph: basic state and types first, then
integral machinery, then the SCF loop that uses those integrals, then the
higher-level methods that build on SCF, and finally the RI and HPC layers that
re-implement the integral assembly underneath all of it.
