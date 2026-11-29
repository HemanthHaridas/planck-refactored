# How should Planck make frequencies cheaper on large systems?

Answered 2026-11-29 (opened as a scope 2026-11-10). Status lives in
`vault/Status/`.

## Answer

**Frequency cost is gradient cost, so remove gradients by symmetry and
spread the remaining ones across MPI ranks. An analytic Hessian is the next
step only if one node's cost still matters.**

Frequencies are semi-numerical: central differences of analytic gradients
(`src/freq/hessian.cpp`, shared by `hartree-fock` and `planck-dft`). A
molecule with N atoms, of which U are symmetry-unique, now costs 6U
gradients instead of 6N, and those 6U are split round-robin over ranks.
Neither change touches the numbers. Frequencies equal the unreduced serial
run to every printed digit.

| Lever | Effect | Measured |
|---|---|---|
| Warm-start each displaced SCF | fewer SCF iterations | 1.04× (cyclohexane), 1.14× (small cases) |
| Symmetry-unique displacements | 6N → 6U gradients | CH4/Td 30 → 12, NH3/C3v 24 → 12, water 18 → 12; none on C1 |
| Displacements across MPI ranks | 6U gradients over R ranks | bitwise equal to serial; cluster speedup not yet measured |

## Why warm starts buy almost nothing

Each displaced SCF starts from the converged reference density, restored
before every call. Before this, it started from the core guess. The
expectation was 2–4×. On C1 cyclohexane/6-31G (18 atoms, 0.05 Å fixed
distortion) it was 1.04× (186.2 → 179.3 s), for two reasons:

- **Iterations:** 19–20 → 14 per displaced SCF, not "a few". A 0.005 Bohr
  displacement leaves the start density about 1e-3 off, and DIIS still
  needs about 10 iterations to reach 1e-10.
- **Share:** SCF iterations are 26 of the 186 s (14 %). The gradients are
  the rest.

On the 12 small HF frequency regression cases it gave 12.8 → 11.2 s
(1.14×). So only removing or spreading gradients can move the cost.

**Never chain from the previous displacement.** The +h and −h SCFs must
start from the same density. Under MPI each rank also sees a different
sequence of displacements, so a chained start would make the result depend
on the rank layout. `planck-dft` used to chain. Both binaries now restore
the reference density inside `compute_hessian` itself.

## Symmetry-unique displacements

Gradients transform as g(R·x) = D_R g(x), where D_R is the 3N×3N Cartesian
representation of operation R: it moves atom a's 3-block to its image atom
and rotates it. Hence H = D_R H D_Rᵀ, and an image atom b = R(a) needs no
displacement of its own:

```
H[:, b] = D_R · H[:, a] · Rᵀ
```

`Symmetry::cartesian_symmetry_operations` builds D_R for every operation of
the full point group (libmsym `msymGetSymmetryOperations`, not the Abelian
subgroup the mode labels use). It builds them on `_standard`, the frame the
Hessian displaces, before the loop, since the gradient runner moves the
frames. When symmetry is off, the molecule is C1 or linear, or an operation
fails to map the geometry, it returns nothing, and every atom is displaced.

CH4 frequencies equal the `use_symm .false.` run to every printed digit,
and that run displaces every atom. On NH3 they agree within 0.2 cm⁻¹. That
gap comes from the input geometry, which is not exactly C3v: with symmetry
off, its E pairs split by 0.07 and 0.39 cm⁻¹.

## Displacements across MPI ranks

The kernels reach MPI only through `src/base/mpi_env.h`. Its communicator
`Mpi::comm()` is `MPI_COMM_WORLD`, except inside `Mpi::ScopedLocal`, where it
is `MPI_COMM_SELF`. There `rank()`/`size()` read 0/1, so the Fock stripe,
the DFT grid slice, the conventional-ERI stripe and RI all take the serial
path. Each rank runs whole displaced gradients on its own.

`compute_hessian` takes its `Mpi::Stripe` over displacements *before*
entering the scope. Each rank fills the columns it owns, and one world
allreduce of the 9N² Hessian assembles them. The symmetry images are filled
after the reduce. A failed displacement is carried to that reduce as a flag.
Returning early would leave the other ranks waiting in the reduce, and
`planck-mpi` shows a missing collective as a hang, not an error.

Rank 0 logs only its own displacements, so the progress lines skip numbers.

## Measurements and gates

- `ch4_td_freq_symmetry_sto3g` (core): Td, two of five atoms displaced,
  frequencies pinned to the unreduced run. It exercises the C3 and S4
  images.
- `water_rhf_freq_mpi_smoke` (2 and 3 ranks; 3 splits the six
  displacements unevenly) and `h2_dft_freq_mpi_smoke` (2 and 4 ranks;
  linear, so no symmetry reduction): frequencies and ZPE equal serial at
  every printed digit (`tests/mpi_smoke_compare.py`). Checked by mutation:
  dropping the Hessian allreduce fails the water case.
- All 21 serial frequency regression cases pass after both changes,
  including the HO2 B2PLYP geomopt+freq case (about 340 s).

## The analytic RHF Hessian

Its own scope: `docs/ANALYTIC_HESSIAN_SCOPE.md`. It beats the semi-numerical
route only with a multi-density Fock build that shares one integral pass
across all CPHF right-hand sides.

## Not done

- **The MPI speedup is not measured.** The displacements share nothing, so
  it should approach linear up to 6U ranks, but a workstation cannot
  measure MPI scaling (`docs/HPC_MPI.md`). It needs a cluster run.
- **Ranks beyond 6U sit idle.** Rank groups would use them: displacements
  across groups, the existing gradient stripe within each group. Wait for a
  profile that needs both.
- **Site-stabilizer reduction.** Within a unique atom, the directions its
  own site symmetry relates are still all displaced (water's O on the C2
  axis). Worth adding only if a profile shows it.
- **The analytic Hessian** (`docs/ANALYTIC_HESSIAN_SCOPE.md`).

## Not in this scope

- Imaginary-mode following in `planck-dft` and under PCM (Open Work, nice to
  have).
- Thermochemistry beyond the ZPE.
