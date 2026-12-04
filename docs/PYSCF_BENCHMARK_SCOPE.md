# How do Planck and PySCF compare on published benchmark sets, run on the same hardware under identical conditions?

Scope, open. Status lives in `vault/Status/`. Existing tooling to build on:
`tests/benchmarks/pyscf_bench.py` (an RHF direct-SCF size ladder) and
`docs/SCF_VS_PYSCF.md`.

## Question

For a published, citable set of molecules, run both codes on the same
machine under the same numerical conditions. For every calculation, report:

| Quantity | Per calculation |
|---|---|
| Energies | total SCF energy; interaction energy where the set defines one |
| Number of steps | SCF iterations (per geometry for optimizations); optimization steps |
| Frequencies | harmonic frequencies at the optimized geometry, and the ZPE |
| Time per iteration | wall time per SCF iteration (median, and the first iteration separately) |
| Total time | wall time of the whole process |
| Memory | peak resident set size of the whole process |

The point is a fair head-to-head: where one code is slower, larger or less
accurate, the table should show it. It should not be tuned for either code.

## The sets

No single published set covers single points, optimizations and
frequencies, so two are used.

**Baker's optimization set: energies, optimization steps, frequencies.**
J. Baker, *J. Comput. Chem.* 14, 1085 (1993). This is 30 organic molecules
and the standard test of geometry optimizers. Shajan, Manathunga, Götz and
Merz compared open-source optimizers on it, *J. Chem. Theory Comput.* 19,
7533 (2023), at HF/6-31G\*\*. Their supporting information holds the
starting geometries. A 2024 study runs the same 30 molecules through PySCF
+ geomeTRIC from those coordinates (arXiv 2404.12842), so a published PySCF
step count already exists to check our PySCF runs against.

Each molecule gets the same chain in both codes: an optimization from
Baker's starting geometry, then frequencies at each code's own optimized
geometry.

**S66: single-point energies, SCF iterations, time per iteration, memory.**
Řezáč, Riley and Hobza, *J. Chem. Theory Comput.* 7, 2427 (2011): 66
noncovalent dimers at fixed geometries, from BEGDB (begdb.com) or Psi4's
database files. The dimers run from 6 to about 30 atoms, which gives a
size ladder for the timing columns. Each dimer and its two monomers make an
interaction energy, an energy with a physical meaning. Counterpoise is
available in both codes. S22 (Jurečka et al. 2006) is the smaller
predecessor and is not used. Its 22 complexes lean towards nucleic-acid
fragments, which S66 was built to correct.

**Out of the first pass:** VIBFREQ (McKemmish group, arXiv 2302.04448, 141
molecules) would test frequencies at scale. Baker's frequencies already
compare the codes against each other. Add VIBFREQ only if a size trend in
the frequency cost needs more points.

## Methods

| Set | Method | Why |
|---|---|---|
| Baker | RHF / 6-31G\*\* | The published comparison's level; analytic gradients and Hessians in both codes |
| S66 | RHF / 6-31G\*, RHF / def2-SVP, B3LYP / def2-SVP | HF isolates the integral engine; B3LYP adds the grid and XC |
| S66, optional | RI-JK B3LYP / def2-SVP with def2-universal-JKFIT | The production route on larger systems |

Every basis comes from Planck's own GBS files in `basis-sets/`. PySCF loads
the same files through `tests/pyscf/input_utils.py`, ECPs included, since
neither set has an element past Kr.

## Identical conditions

Each row says what to set in each code, or how to report a difference that
cannot be removed.

| Condition | Planck | PySCF |
|---|---|---|
| Basis functions | `basis_type spherical` | `mol.cart = False` |
| Bohr constant | CODATA 2018, fixed | `unit = 0.529177210903` (input_utils) |
| SCF convergence | `tol_energy 1e-10`, `tol_density 1e-8` | `conv_tol 1e-10`, `conv_tol_grad 1e-5` (√ of the density tolerance in PySCF's convention; record both values in the table) |
| SCF algorithm | `scf_mode direct`, DIIS, default `diis_dim 8` | direct SCF, DIIS space 8; force direct (below) |
| Initial guess | `guess sad` | `init_guess = 'minao'` (closest; the guesses differ, so report the iteration counts with that note) |
| Integral screening | `tol_eri 1e-12` | `direct_scf_tol 1e-12` |
| Point-group symmetry | `use_symm .false.` | `mol.symmetry = False` |
| DFT grid | default `pyscf-nwchem-2.13@fine` | `grids.level = 5` with `nwchem_prune`, the same grid point for point |
| Threads | `OMP_NUM_THREADS=N` | `OMP_NUM_THREADS=N`, `lib.num_threads(N)` |
| Memory limit | none | `max_memory` high enough that PySCF never refuses work, which also means it must be forced direct |
| Optimizer convergence | `geomopt_grad_tol 1.5e-5` (max force) | geomeTRIC `gau_tight` (max force 1.5e-5) |
| Hessian | `hessian analytic` (RHF) | `mf.Hessian()` (analytic) |

Rules that come from earlier Planck-vs-PySCF work:

- **Force PySCF direct.** `RHF.get_jk` stores the 8-fold ERI tensor
  whenever it fits under `max_memory`, whatever `direct_scf` says. A small
  case then runs conventional SCF and its timing measures a different
  algorithm. `pyscf_bench.py` sets `_is_mem_enough` to false and asserts no
  tensor was stored; the harness does the same.
- **Symmetry off on both.** Planck's `use_symm` runs a different
  (full point-group) code path.
- **Gradient references need `conv_tol_grad`.** PySCF's default
  √`conv_tol` left a 3e-8 Ha/Bohr gap that looked like a Planck defect.
- **Optimizers differ by design.** Planck runs IC-BFGS; PySCF runs
  geomeTRIC with its TRIC coordinates. The step count is a property of each
  code's optimizer and is reported as such. Both must start from the same
  coordinates and stop on the same max-force criterion.
- **Frequencies at each code's own minimum.** Each code takes its
  frequencies at its own optimized geometry, and the table also reports the
  RMSD between the two minima. A run that copies one code's geometry into
  the other measures nothing.

## Measurement

- **Total time and memory:** each run is its own process under
  `/usr/bin/time -l` (macOS: wall time and maximum resident set size) or
  `/usr/bin/time -v` (Linux). The process includes Python start-up and
  module import for PySCF, and the binary's start-up for Planck. Both are
  reported, together with the time to the first SCF iteration, so start-up
  cost is visible rather than hidden.
- **Time per iteration:** Planck prints a time per SCF iteration. PySCF
  prints one per cycle at `verbose = 4`, or the harness wraps `mf.kernel`
  with a callback that records the time stamps. Report the median over the
  iterations after the first, and the first separately (it carries the
  guess and the screening set-up).
- **Steps:** SCF iterations from each log; optimization steps from Planck's
  optimizer log and from geomeTRIC's progress.
- **Repeats:** every timing runs three times on an idle machine, after one
  discarded warm-up run, and the median is reported. Runs go one at a time,
  never in parallel with anything else.
- **Recorded with every table:** the machine (CPU model, cores, memory),
  OS, compiler and flags, Planck commit and build type, and the PySCF,
  libcint and NumPy versions with the BLAS NumPy links against.
- **Memory caution:** on this 8 GB development Mac, runs within 2 GB of
  the limit are not timed; swap would distort them. Larger cases go to a
  cluster node (`tests/benchmarks/CLUSTER_RUNBOOK.md`).

## Accuracy checks inside the benchmark

The table is only meaningful if both codes computed the same thing:

- **Energies:** agree to the SCF tolerance, |ΔE| ≤ 1e-8 Eh, on every
  single point. A larger difference is investigated before any timing is
  reported.
- **Optimized geometries:** final energies within 1e-7 Eh and RMSD within
  1e-3 Å. A different stationary point is reported as such. Each such
  minimum's lowest frequency is checked, since an optimizer can stop on a
  saddle.
- **Frequencies:** agree to 0.1 cm⁻¹ when taken at a common geometry. This
  is a separate, untimed check that separates Hessian accuracy from
  geometry differences.
- **Interaction energies (S66):** agree to 1e-8 Eh between the codes. The
  published CCSD(T) reference is not the target, since HF and B3LYP will
  not reproduce it.

## Harness

`tests/benchmarks/pyscf_benchmark_sets/` (new), stdlib plus the PySCF venv
in `tests/pyscf/.venv`:

- `fetch.py`: downloads the two sets once into a gitignored cache and
  writes one XYZ per structure with the source citation in its comment line.
- `make_inputs.py`: from one XYZ and one method, writes the Planck `.hfinp`
  and the PySCF script from a single condition table (the table above), so
  the two cannot drift apart.
- `run.py`: runs a list of jobs one at a time under `/usr/bin/time`,
  repeats, and stores raw logs plus a JSON record per run.
- `report.py`: parses the logs into the table (CSV and Markdown) and runs
  the accuracy checks, marking any row that fails them.

## Steps

1. **Fetch and pin the sets:** both sets cached and converted to XYZ, with
   checksums. Baker's coordinates are taken from Shajan et al.'s supporting
   information. The step closes when a 3-molecule sample reproduces the
   published PySCF + geomeTRIC step counts within ±1.
2. **Single-point harness on S66** at RHF/6-31G\*: energies, SCF
   iterations, time per iteration, total time and memory for every dimer.
   The accuracy gate (|ΔE| ≤ 1e-8) must pass on all 66.
3. **B3LYP on S66**, grids matched. RI-JK runs only if both codes run it on
   the same auxiliary basis.
4. **Baker optimizations and frequencies** at RHF/6-31G\*\*: optimization
   steps, energies, frequencies, times and memory, with the geometry checks.
5. **Report:** the tables, the machine record and a short reading of where
   each code wins and why, written as the answer to this doc's question.

## Not in this scope

- Correlated methods (MP2, CCSD(T)). They have their own benchmarks
  (`docs/CCSD_T_SIZE_SCOPE.md`) and would multiply the run time of this one.
- Multi-node and MPI scaling. One node, one process; MPI is a separate
  question.
- GPU builds of either code.
- Accuracy against experiment or against the sets' own CCSD(T) references;
  this benchmark compares the two codes, not the methods.
