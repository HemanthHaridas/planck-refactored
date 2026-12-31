# How should a double-hybrid gradient use more than one thread and one rank?

Scoped 2026-12-30. All five steps are done; what is left is the MPI scaling measurement (cluster). Open Work §2 item 1: RI-DH
under MPI, and the conventional Eq. 47 traversal. Builds on
`docs/RI_DH_GRADIENT.md`, `docs/RI_MPI_SCOPE.md`, `docs/HPC_MPI.md` and
`docs/DH_IMPLEMENTATION.md` (its §9 extension rules).

## Short answer

- **RI-DH under MPI is correct, RKS and UKS**, and matches serial at 2 and 3
  ranks. UKS was refused by one condition until step 2.
- **The grid was the large part left to split (done, step 3).** The f_xc
  response, XC-II and the KS XC gradient were 60 % of a 6-31G\* RI-DH gradient,
  and every rank ran them whole. The speedup is not measured yet.
- **A serial defect came first (fixed, step 1).** The T2 amplitudes were read
  from the scratch file one element at a time: 15–17 % of the run in 6-31G\*,
  37 % in cc-pVTZ.
- **The conventional Eq. 47 term runs in the shared gradient loop (done,
  step 4).** It was 86 % of a conventional DH gradient. C1 H2O2 / 6-31G\* went
  from 34.9 to 5.5 s on one thread and from 31.4 to 1.8 s on four.

| Step | What | Helps | Size |
|---|---|---|---|
| 1 (done) | Read T2 by tile | every RKS DH gradient | small |
| 2 (done) | Admit UKS under MPI; MPI gates | UKS, all later steps | small |
| 3 (done) | Split the grid terms over ranks | RI-DH under MPI | medium |
| 4 (done) | Eq. 47 through the shared gradient loop | conventional DH; MPI for HF, KS and MP2 gradients too | medium |
| 5 (done) | Eq. 46 under RI-JK in one pass | RI-JK DH, larger bases | small; 20 % of the cc-pVTZ run |

## Where it stood (measured 2026-12-30, before steps 1–4)

C1 H2O2, B2PLYP, spherical 6-31G\*, default grid (133,036 points), M-series
laptop with 4 performance cores and 8 GB. Wall seconds, single runs:

| Run | 1 thread | 4 threads | MPI 1 | MPI 2 | MPI 4 |
|---|---:|---:|---:|---:|---:|
| Conventional | 36.3 | 33.0 | – | – | 38.5 |
| RI PT2 | 5.7 | 2.2 | 6.6 | 5.8 | 7.9 |
| RI-JK + RI PT2 | 4.6 | 2.1 | 4.4 | 5.1 | 7.6 |

MPI runs use one thread per rank. All gradients in each row are identical to
the last printed digit. A laptop cannot measure MPI scaling
(`docs/HPC_MPI.md`), so read the MPI columns only as "no gain, and correct".

UKS, CH3 / spherical 6-31G\* on the V4 grid, trial build without the refusal,
energy and all gradient components against `planck-dft`: RI PT2 ≤ 2.1e-14,
RI-JK + RI PT2 ≤ 4.3e-14, at 2 and 3 ranks.

**Profiles**, one thread, inclusive share of the run (`sample`, 5 ms; the
profiles ran side by side, so use the shares, not the times):

| Phase | Conv. 6-31G\* | RI 6-31G\* | RI-JK + RI 6-31G\* | RI-JK + RI cc-pVTZ | Split over ranks then |
|---|---:|---:|---:|---:|---|
| Eq. 47, four-centre | 86 % | – | – | – | no |
| XC-II | 4 % | 27 % | 31 % | 16 % | no |
| f_xc response | 3 % | 22 % | 26 % | 16 % | no |
| KS XC gradient | < 1 % | 3 % | 4 % | 2 % | no |
| T2 tile reads | 2 % | 15 % | 17 % | 37 % | no |
| Exact J/K, all builds | 2 % | 18 % | – | – | yes |
| Eq. 46 on the fit | – | – | 6 % | 11 % | mostly |
| KS SCF | 2 % | 11 % | 10 % | 10 % | mostly |

The rows overlap slightly (the SCF includes its own J/K) and are not
exhaustive.

## Step 1 — read T2 by tile (done 2026-12-30)

`DHPT2AmplitudeDensity::read_pair_tile` filled its tile through `tilde()`,
which calls `t2_at` twice per element. With the scratch source each call locked,
seeked and read one `double`. The 2026-12-29 fix had made
`ScratchT2Source::read` fast for a tile, but this caller still asked for 1 × 1
tiles.

- **The tile reader** now reads its rectangle once, plus one exchange rectangle
  per occupied pair it touches: the partners t_ij^ba of a block (a, b) are the
  block (i b, j a). Nothing outside the needed elements is read.
- **`fill_amplitudes`** (the Eq. 47 channel, fitted and four-centre) takes one
  occupied row at a time from the tile reader. A failed read becomes NaN, which
  the consumers refuse.
- **The scratch file name carries the process id**, so two ranks on one node
  cannot pick the same name.
- `tilde()` stays for the dense and legacy reference branches that only the
  tests take.

**Result.** C1 H2O2, spherical cc-pVTZ, RI-JK + RI PT2, one thread, single
runs: 22.0 → 13.3 s. The tile reads fell from 37 % of the profile to 1.2 %.
Results JSON is byte-identical, old against new, on 15 RKS double-hybrid inputs
(energies and gradients; conventional, RI, RI-JK, Cartesian, spherical, frozen
core and frozen virtual). `planck-dh-pt2-amplitude-density` checks every
rectangle of a 3 × 4 source against Eq. 39 and counts the reads; a swapped
exchange block fails it.

With the reads gone, the same cc-pVTZ profile is XC-II 29 %, f_xc response 26 %,
Eq. 46 on the fit 20 % and the KS SCF 12 %, so step 5 now shows.

## Step 2 — admit UKS under MPI (done 2026-12-30)

`build_udh_gradient_correction` (`src/dft/udh_driver.cpp`) no longer refuses a
distributed run. Nothing behind the check needed it.

Six `*_mpi_smoke` cases (`extended`), the first for double hybrids. Each
compares the energy, the correlated total and every gradient component with
serial at 2 and 3 ranks, `--atol 1e-9`:

- RKS: RI PT2, RI-JK + RI PT2 (H2O2, spherical 6-31G\*), and RI PT2 with
  frozen core (water, 6-31G)
- UKS on the V4 grid (CH3): RI PT2 and RI-JK + RI PT2 (spherical 6-31G\*), and
  conventional with frozen core (6-31G)

All six pass. A one-off UKS optimization with frequencies (HO2 / STO-3G) under
MPI also equals serial at 2 and 3 ranks: energy within 1.2e-13 Eh, frequencies
and ZPE to every printed digit. It takes about ten minutes, so it is not a
case.

A conventional RKS case follows step 4, which makes it short.

All ranks run the same GMRES, so they must take the same number of iterations.
They do because every reduced operator is the same on every rank. Any new
split must keep that: reduce before the result reaches the solver.

## Step 3 — split the grid terms (done 2026-12-31)

Each of the three terms is a sum over grid points whose integrand needs only
that point's densities. So each rank evaluates its own points, and one small
reduce finishes the term:

| Term | Reduced |
|---|---|
| f_xc response, RKS and UKS | nb² per spin and trial density |
| XC-II, RKS and UKS | natoms × 3 per part |
| KS XC gradient (every KS gradient, not only double hybrids) | natoms × 3 |

**A rank's share is a grid of its own.** `DFT::RankGrid`
(`src/dft/ks_potential.h`) cuts this rank's whole 128-point blocks out of the
molecular grid and the screened AO blocks. The XC code sums over the grid it is
given, so it runs unchanged, and densities and libxc values are split with it.
The scope first planned a point range through every XC function. That would have
touched each builder and the by-point LDA loops, where a missed range counts a
term once per rank.

- **The reduces are in the callers.** The XC code is in `planck_dft_xc_*`, which
  ignores `USE_MPI` by design (`cmake/PlanckPolicyLibraries.cmake`): a `Mpi::`
  call there would silently be the serial one. `RankGrid` may be included only
  from `planck_dft_core_*` and the libraries above it.
- **The response callbacks reduce**, so the Z-vector, R(D′) and the overlap
  density inherit the split, and every rank's GMRES sees the same operator.
- **A failure on one rank fails all of them.** `RankGrid::reduce` sums an error
  flag first; otherwise the other ranks would wait in a reduction that the
  failed one never reaches.
- **UKS also rebuilds its physical Fock matrix on the SCF's slice**, which
  already existed.
- **Not split:** the VV10 part of a KS gradient, and the other f_xc callers
  (SOSCF, stability, polarizability, analytic Hessians). They keep the whole
  grid on every rank.
- **Memory:** a rank copies its share of the AO blocks, 1/size of the full set
  it already holds.
- Serial runs, and displacements under `ScopedLocal`, use the full grid without
  a copy.

**Gates.** Serial results JSON is byte-identical, old against new, on 12 energy
and gradient inputs (RKS and UKS; double hybrid, hybrid, meta-GGA, VV10, ECP;
Cartesian and spherical). The six cases of step 2 pass at 2 and 3 ranks, and so
do two new ones for plain KS gradients: `water_dft_b3lyp_gradient_mpi_smoke` and
`water_cation_uks_wb97mv_gradient_mpi_smoke`. Dropping any one of the five
reduces fails its case (gradient off by 9e-4 to 0.2 Ha/Bohr, or no Z-vector
convergence). An error injected on one rank ends the run on all of them.

**Not measured: the speedup.** The grid terms were 60 % of the RI-JK + RI 6-31G\*
profile before step 1, which bounds the gain. Scaling needs the cluster, with the
runs of `docs/FREQUENCY_CLOSURE_SCOPE.md` piece D.

## Step 4 — Eq. 47 through the shared gradient loop (done 2026-12-31)

**The old path** visited every ordered AO quartet, nb⁴ of them, and called the
Obara–Saika derivative of one component for each: no permutational symmetry, no
sharing within a shell block, no screening, one thread. The back-transform in
front of it restarted from the raw amplitudes for every (τ, κ, ν) tile.

**Now** `contract_dh_eq47_direct` (`src/dft/dh_integrals.cpp`) builds the pair
density for a batch of bra shells and hands it to the shared loop of
`src/gradient/two_electron_gradient.h`, which already had block kernels,
screening, 8-fold symmetry, threads and fixed-order sums.

- **A batch is a set of whole first bra shells**, up to 256 MB and at least one
  shell. For each bra AO pair (μ ≤ ν) it holds one nb² matrix.
- **One amplitude pass per batch**, then matrix products:
  H(μ) = C_μ A, X = H(μ) C_ν, G = C_o X C_vᵀ, costing
  nb·o²v² + nb²·o·v² + nb³·o·v + nb⁴·o.
- **G is folded as it is built**, over μ↔ν, κ↔τ and bra↔ket. Bra↔ket always comes
  from both sides of a channel, because the UKS αβ channel is not symmetric. For
  the symmetric channels that repeats work; a flag to skip it would be a way to
  get αβ silently wrong.
- **The loop takes folded densities and a subset of bra shells**
  (`two_electron_gradient_folded`, `BraSubset`). The elementwise callback of the
  HF, KS, MP2 and CASSCF gradients is an adapter over it, so there is one loop.
- **MPI.** Without a subset the loop deals its bra pairs round-robin and reduces
  natoms × 3, so every exact-integral gradient is split. With one, the caller
  owns the split: Eq. 47 gives each rank whole first shells, amplitude products
  included. Under `ScopedLocal` both turn off.
- **The engine follows the input.** Eq. 47 always used Obara–Saika before.
- **The AO tile stream moved to `tests/dh_pair_stream.h`** as an independent
  reference, with its workspace ledger.

**Result.** C1 H2O2, B2PLYP, conventional, spherical 6-31G\*, wall seconds,
single runs on a quiet laptop:

| Threads | Before | After |
|---:|---:|---:|
| 1 | 34.9 | 5.5 |
| 4 | 31.4 | 1.8 |

It is now as fast as the RI PT2 run on this molecule. Conventional DH still holds
the nb⁴ AO tensor for the Eq. 40 sectors, and UKS holds full T2 arrays, so large
systems should use RI.

**Gates**

- `planck-dh-ri-integrals`: Eq. 47 against the literal sum over ordered quartets,
  3e-15 relative, with a synthetic channel that has no bra↔ket symmetry; engines
  OS, HGP and Auto; one shell per batch and everything in one batch; bitwise at 1
  and 4 threads; nonfinite amplitudes refused. Dropping one side of the channel
  misses by 0.75.
- Molecular, old against new: nine conventional DH gradients (RKS and UKS,
  Cartesian and spherical, frozen core and virtual) within 7e-13 Ha/Bohr. The
  energy FD was not repeated: it resolves about 1e-9, and the old gradients
  passed it.
- 42 HF, MP2 and CASSCF gradients: results JSON byte-identical in serial.
- MPI at 2 and 3 ranks: new cases for RHF, UHF, RMP2 and conventional B2PLYP.
  Dropping the loop's reduce or the Eq. 47 reduce fails them (5.6e-3 to 4.3
  Ha/Bohr); an error injected on one rank ends the run on all of them. MPI
  scaling is not measured.

## Step 5 — Eq. 46 under RI-JK in one pass (done 2026-12-31)

`DHFittedJK::separable_gradient` got the bilinear term by polarization of the SCF
gradient: nine RI gradient passes for RKS and fifteen for UKS. Now
`build_ri_bilinear_two_electron_gradient` (`src/post_hf/ri/ri_eri.cpp`) builds one
three-index density for the whole term and contracts it once:

    γ3[Q] = D c^P_Q + P c^D_Q + Σ_x f_x (D_x X[Q] P_x + P_x X[Q] D_x)

c^P_Q projects P on fit function Q. D and P must be symmetric. P is an SCF density
of rank o, so each D X[Q] P costs nb²·o.

**Result.** C1 H2O2, B2PLYP, spherical cc-pVTZ, RI-JK + RI PT2, single runs:
13.5 → 11.3 s on one thread and 5.6 → 4.9 s on four.

**Gates**

- `planck-dh-ri-integrals`: 1.8e-15 against the dense fitted derivative (5.8e-15
  before), with two exchange terms, as UKS has.
- The RI-JK DH gradients (H2O2 RKS, CH3 UKS) agree with the old route to
  7e-15 Ha/Bohr, cc-pVTZ to 3e-14, identical at 1 and 4 threads.
- 14 RI-JK SCF gradients and frequency runs are byte-identical: they share two
  helpers with the new builder.
- The two RI-JK DH MPI cases cover its split over fit functions.

## Not in this scope

- **Distributing memory** (the RI tensor, M2 of `docs/RI_MPI_SCOPE.md`; the T2
  amplitudes). Each rank keeps its own copy.
- **MP2's dense pair density.** RMP2 and UMP2 conventional gradients hold an
  nb⁴ Γ. The step 4 batches could replace it; that is a separate change
  with its own gates.
- Double-hybrid frequencies: they already split whole displacements over ranks.
