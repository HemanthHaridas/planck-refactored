# How should a double-hybrid gradient use more than one thread and one rank?

Scoped 2026-12-30. Steps 1 and 2 are done; steps 3–5 are not started. Open Work §2 item 1: RI-DH
under MPI, and the conventional Eq. 47 traversal. Builds on
`docs/RI_DH_GRADIENT.md`, `docs/RI_MPI_SCOPE.md`, `docs/HPC_MPI.md` and
`docs/DH_IMPLEMENTATION.md` (its §9 extension rules).

## Short answer

- **RI-DH under MPI is already correct, but extra ranks do not pay.** RKS
  matches serial to every printed digit at 1, 2 and 4 ranks. UKS was refused by
  one condition until step 2; it matches serial at 2 and 3 ranks.
- **The RI pieces are not what is left to split; the grid is.** The f_xc
  response, XC-II and the KS XC gradient are 60 % of a 6-31G\* RI-DH gradient,
  and every rank runs them whole.
- **A serial defect came first (fixed, step 1).** The T2 amplitudes were read
  from the scratch file one element at a time: 15–17 % of the run in 6-31G\*,
  37 % in cc-pVTZ.
- **The conventional Eq. 47 term belongs in the shared gradient loop.** It is
  86 % of a conventional DH gradient. The loop already does the same quartets
  for Eq. 46 in about 0.1 % of the time. Threads then come with it, and ranks
  with one stripe.

| Step | What | Helps | Size |
|---|---|---|---|
| 1 (done) | Read T2 by tile | every RKS DH gradient | small |
| 2 (done) | Admit UKS under MPI; MPI gates | UKS, all later steps | small |
| 3 | Split the grid terms over ranks | RI-DH under MPI | medium |
| 4 | Eq. 47 through the shared gradient loop | conventional DH; MPI for HF, KS and MP2 gradients too | medium |
| 5 | Eq. 46 under RI-JK in one pass | RI-JK DH, larger bases | small; 20 % of the cc-pVTZ run |

Step 3 uses the gates of step 2. Step 4 is independent.

## Where it stood (measured 2026-12-30, before steps 1 and 2)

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

| Phase | Conv. 6-31G\* | RI 6-31G\* | RI-JK + RI 6-31G\* | RI-JK + RI cc-pVTZ | Split over ranks today |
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

## Step 3 — split the grid terms

Each of the three terms is a sum over grid points whose integrand needs only
that point's densities. So a rank can evaluate its own blocks of points and one
small reduce finishes the term:

| Term | Where | Reduced |
|---|---|---|
| f_xc response | `RKSXCKernel::apply_batch`, `UKSXCKernel::apply_batch` | nb² per trial density |
| XC-II, RKS | the builders under `build_dh_eq33_complete_xc_ii_gradient` | natoms × 3 per part |
| XC-II, UKS | `build_udh_{lda,gga}_complete_xc_ii_gradient` | natoms × 3 per part |
| KS XC gradient | `compute_xc_nuclear_gradient_{rks,uks}` | natoms × 3 |

**The library boundary decides the shape.** The f_xc kernels, UKS XC-II and
the KS XC gradient are in `planck_dft_xc_*`, which ignores `USE_MPI` by design
(`cmake/PlanckPolicyLibraries.cmake`). A `Mpi::` call there, or in
`ao_grid.h`, would silently be the serial one. Follow the SCF instead: the XC
function takes a point range, and the caller in `planck_dft_core_*` or
`planck_dft_workflow_*` passes this rank's range and reduces.

- **Range in whole 128-point blocks.** `mpi_grid_slice` splits by point, but
  these loops run by AO block. Add a block-aligned slice beside it.
- **`evaluate_density_on_grid` already takes a range.** The densities stay
  local to the rank and are never reduced.
- **The RKS and UKS response callbacks are the reduce points**, so the Z-vector,
  R(D′) and the overlap density all inherit the split.
- **The LDA moving-grid loops run by point**, not through
  `sum_dense_ao_blocks`, and need the range too. LDA double hybrids are rare,
  but an unsliced term beside a reduce would count k times.
- **Other callers keep the whole grid** (SOSCF, stability, polarizability,
  analytic Hessians). The default range is everything. Splitting them later is
  one line each at their callers.

**Expected.** On the RI-JK + RI 6-31G\* profile, the grid terms add 60 % of
the run to what is split, and step 1 has removed most of another 17 %. This is a
bound from shares, not a measured speedup.

**Gate:** the step 2 cases; serial output bitwise unchanged; drop each reduce
in turn and check that a case fails. Scaling is measured on the cluster with
the runs of `docs/FREQUENCY_CLOSURE_SCOPE.md` piece D.

## Step 4 — Eq. 47 through the shared gradient loop

### Why it is slow

`contract_dh_eq33_two_electron_direct` visits every ordered AO quartet,
nb⁴ of them. For each it builds two `ShellPair`s and calls the
Obara–Saika derivative of one component. So it has no permutational symmetry
(8×), no sharing within a shell block, no Schwarz screening and one thread. The
back-transform in front of it also restarts from the raw amplitudes for every
(τ, κ, ν) tile. Four threads give 36.3 → 33.0 s.

The derivative calls are 80 of the 86 %, so threading this loop as it is would
at best divide the cost by the core count. The shared loop does far better on
one thread.

### Design

`HartreeFock::Gradient::two_electron_gradient`
(`src/gradient/two_electron_gradient.h`) already has the block kernels,
screening, 8-fold symmetry, threads and fixed-order sums. It asks for Γ one
element at a time, and a dense Γ would be a second nb⁴ array, which
`docs/DH_IMPLEMENTATION.md` §7 forbids. So feed it Γ in batches of bra pairs:

1. **Batch the bra shell-group pairs** to a fixed memory budget (about
   256 MB). A batch of m AO pairs holds m · nb² doubles.
2. **Build the batch's Γ from the amplitudes**, one shell τ at a time:
   t(ia,jb) → (ia|jτ), once per τ; then (ia|κτ) for the batch's κ; then
   (μν|κτ). These are matrix products. Total cost is
   o²v²·nb + o²v·nb² + o·v·nb³ + o·nb⁴, with no repeated amplitude pass.
3. **Fold as it is built.** Store S(μν|κτ) = P(μν|κτ) + P(κτ|μν), summed
   over μ↔ν and κ↔τ. The RKS and same-spin UKS channels are symmetric under
   bra ↔ ket. The UKS αβ channel is not, so it is transformed from both sides.
   This is the same trap as `symmetrize` in `docs/RI_DH_GRADIENT.md`.
4. **Run the loop over that batch's bra pairs**, all Q ≥ P. The loop gains a
   bra range and a callback that returns the already-permuted Γ. The existing
   per-element callback becomes one adapter over it, so there is still one
   loop.

The Eq. 46 term keeps its own pass: it is about 0.1 % of the run, and the tests
compare the two parts separately.

**MPI in the same step.** `two_electron_gradient` has no rank split today, so
exact-integral HF, KS and MP2 gradients repeat the whole loop on every rank.
Stripe the bra pairs inside the loop and reduce natoms × 3 at its end; for
Eq. 47 stripe the batches, so that the amplitude products are split too. Under
`ScopedLocal` (Hessian displacements) both turn off by themselves.

**Delete:** `for_each_dh_pair_ao_block`, its tile sizes and the
`DHEq47BlockWorkspace` ledger leave production. `tests/dh_dense_oracle.h`
builds its dense tensors from that stream today, so move the stream into the
tests rather than deleting it. It is itself checked against a literal
eight-index sum in `tests/dh_o5_backtransform.cpp`, which makes it an
independent reference for the new path.

### Gates

- **Component:** Eq. 47 against the dense literal contraction
  (`tests/dh_o5_backtransform.cpp`, `tests/dft_coulomb_response.cpp`,
  `tests/udh_two_particle_density.cpp`), with synthetic UKS αβ amplitudes that
  have no bra ↔ ket symmetry. Dropping the second αβ side must fail.
- **Batching:** the same gradient for a one-pair budget and an unlimited one.
- **Threads:** bitwise at 1 and 4 threads.
- **Engines:** `engine os` and `auto` agree. Eq. 47 always uses Obara–Saika
  today; it will follow the input.
- **Molecular:** every pinned conventional DH gradient. Expect changes near
  1e-12 from screening, as when Eq. 46 moved to this loop. Repeat the energy FD
  on C1 H2O2 (RKS) and CH3 (UKS).
- **MPI:** an exact RHF, a UHF, an RMP2 and a B2PLYP gradient at 2 and 3 ranks,
  each failing when its reduce is removed.

**Expected.** Without Eq. 47 the 36.3 s run has about 5 s left, close to the
RI PT2 run. The Eq. 47 derivative pass should cost about what Eq. 46's does.
The matrix products are extra and unmeasured.

**What this does not fix.** Conventional DH still holds the nb⁴ AO tensor for
the Eq. 40 sectors, and UKS holds full T2 arrays. Large systems should use RI.
Step 4 makes the conventional route a usable reference and default for small
ones.

## Step 5 — Eq. 46 under RI-JK in one pass

`DHFittedJK::separable_gradient` gets the bilinear term by polarization: nine
RI gradient passes for RKS and fifteen for UKS. It is 20 % of
the cc-pVTZ run after step 1. A three-index density bilinear in (D, P) needs one
pass.

## Not in this scope

- **Distributing memory** (the RI tensor, M2 of `docs/RI_MPI_SCOPE.md`; the T2
  amplitudes). Each rank keeps its own copy.
- **MP2's dense pair density.** RMP2 and UMP2 conventional gradients hold an
  nb⁴ Γ. The step 4 batches could replace it, but that is a separate change
  with its own gates.
- Double-hybrid frequencies: they already split whole displacements over ranks.
