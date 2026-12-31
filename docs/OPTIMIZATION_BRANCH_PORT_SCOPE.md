# How should the `optimization` branch reach `devel`?

Scoped 2026-12-31. Open Work §13. That branch holds seven performance changes
(#239–#246), written on 2026-12-17 and merged there but not into `devel`. It is 213
commits behind and conflicts in three files.

## Short answer

- **Port five pieces on `perf/optimization-port`; do not merge the old branch.** Two of
  the seven are superseded. After the port, retire `optimization`.
- **A2 comes first.** Range-separated hybrids run 4–8× slower than they need to.
  Benzene HSE06 / 6-31G\* goes from 58 to 7.5 s for an energy and from 109 to 11 s for
  a gradient.
- **A2 needs an addition.** The branch enables the fast derivative kernels, but the
  gradient loop never sends them a screened kernel.
- **D2 must not be ported as written.** It would make coupled-cluster results depend
  on the thread count on Linux. A safer form is as fast where it matters.

| Step | Piece | What it does | Gain | State on the branch |
|---|---|---|---|---|
| 1 | A2 + addition | Block kernels for erf/erfc four-centre integrals and derivatives | 4–10× on range-separated hybrids | ported; new gates to add |
| 2 | D1 | Davidson keeps H·V between iterations | 2.3–3.2× on FCI | ported |
| 2 | A1 | RI-K does one product per fit function, not two | 1.08–1.13× on RI-JK | ported |
| 3 | B1, KS part | J and full-range K in one integral pass | 1.2–1.5× on hybrid KS | ported |
| 4 | B1, UKS double-hybrid part | The same for the UKS response | not measured | not started; rewrite |
| 5 | D2, safer form | Less overhead per CC contraction | 1.06× on CCSD(T) | ported; optional, thread gate to add |
| – | B2 | Threaded RKS f_xc kernel | superseded by #272 | – |
| – | A3 | Conventional ERI tensor on the block kernels | superseded by #302 | – |

The branch starts from #304 with `devel` merged in (`d83ff9f66`), because step 1 edits
the gradient loop #304 changed. It cannot merge before #304. Each step is its own
commit, so a step can be dropped or split out.

## What was measured

A trial port of A1, A2 with its addition, the KS part of B1, D1 and the safer D2, on
the same base as the branch. Laptop with 4 performance cores, 4 threads, best of two
runs, wall seconds. Benzene and the HSE06, CAM-B3LYP and B3LYP rows are spherical.

| Piece | Case | Before | After | |
|---|---|---:|---:|---:|
| A2 | benzene HSE06 / 6-31G\*, energy | 57.7 | 7.5 | 7.7× |
| A2 | benzene CAM-B3LYP / 6-31G\*, energy (B1 also contributes) | 58.5 | 6.9 | 8.5× |
| A2 | water HSE06 / cc-pVTZ, energy | 11.2 | 2.5 | 4.5× |
| A2 | benzene HSE06 / 6-31G\*, gradient, as on `optimization` | 109.0 | 57.9 | 1.9× |
| A2 | the same, with the addition | 109.0 | 11.1 | 9.8× |
| D1 | Be FCI / 6-31G\* | 0.84 | 0.26 | 3.2× |
| D1 | O2 FCI / STO-3G | 0.29 | 0.13 | 2.3× |
| B1 | benzene B3LYP / cc-pVDZ, energy | 10.1 | 6.6 | 1.5× |
| B1 | benzene B3LYP / 6-31G\*, gradient | 6.9 | 5.5 | 1.2× |
| A1 | 12 waters, RHF RI-JK / 6-31G\* | 1.94 | 1.72 | 1.13× |
| A1 | benzene, RHF RI-JK / cc-pVTZ | 1.25 | 1.15 | 1.08× |
| D2 | water dimer CCSD(T) / cc-pVTZ, as on `optimization` | 17.9 | 17.0 | 1.05× |
| D2 | the same, safer form | 17.9 | 16.8 | 1.06× |

Energies agree with the current code to 2e-12 Eh and gradients to 3e-12 Ha/Bohr. On
the trial build, 263 of 265 related regression cases pass; the two failures are the
known `water_rccsdt_sto3g` and `ch4_rccsdt_sto3g`. All 73 related unit tests pass.

**Not measured:** Linux, MPI, other compilers, and the UKS double-hybrid part of B1.
The full suite has not run on the port.

## Step 1 — A2: range-separated hybrids on the block kernels

`ffbed98e5` applies cleanly. It lets the last HGP kernel of the Auto chain accept
erf/erfc integrals (`auto_block_eri.h`, `hgp_block_eri.h`) and enables them in the
derivative chain (`auto_deriv_block_eri.h`, `hgp_deriv_block_eri.h`). Coulomb quartets
take the same kernels as before.

**The addition** is in `src/gradient/two_electron_gradient.h`.
`accumulate_folded_eri_gradient` takes the block path only for Coulomb, so screened
gradients stay on the per-component loop. Drop that condition, and pass the kernel and
ω into `accumulate_block_eri_gradient`: to its `BlockEriRequest`, and to the
per-component fallback for quartets the chain declines. The fallback matters: without
it, a declined screened quartet would silently get Coulomb derivatives.

- **Gates.** Existing: `h2_hse06_ccpvtz_gradient_engine_os_vs_auto`,
  `planck-eri-engine-validation`, `planck-eri-derivative-kernels`. New: an
  `os,auto` gradient comparison on a C1 molecule with d functions, for HSE06 (erfc)
  and CAM-B3LYP (Coulomb plus erfc), and a UKS one.
- **Mutation:** pass Coulomb instead of the screened kernel; the new cases must fail.
- **Docs.** This is C5 of `docs/ERI_SHELL_QUARTET_FOCK_BUILD.md` for the HGP kernel.
  Update that table, `docs/RI_KERNEL_PERFORMANCE.md`, and the "Coulomb only" comments
  in the kernel headers.

## Step 2 — D1 and A1

**D1** (`c883fc6f6`, `src/post_hf/ci/ci.cpp`) applies cleanly. The Davidson solver
recomputed H·V for the whole subspace in every iteration. It now applies H only to new
vectors. That needs the old vectors to stay fixed, so only the new ones are
orthogonalized, twice.

- **Gates:** the PySCF CASSCF cases, both
  `water_casscf_sa2_sto3g_sad_guess{,_uphill}` cases, and
  `water_casscf44_c1_ccpvdz_threads{1,4}`. All passed in the trial.
- **Watch:** CASSCF calls this solver, and one of its cases once changed basin on a
  2e-11 step. Compare iteration counts as well as energies.

**A1** (`0f8a04ba7`, `build_ri_k` in `src/post_hf/ri/ri_eri.cpp`) applies cleanly. A
positive semidefinite density needs one product per fit function. Any other symmetric
low-rank density scales the first product instead of forming a second.

- **Gates:** `planck-ri-jk-equivalence`, the RI-JK cases, and the RI-JK SOSCF and
  stability cases, whose trial densities are indefinite and take the second path.

## Step 3 — B1 for KS

From `17d2d1600`, take only `src/dft/ks_potential.cpp` and
`src/dft/ks_orbital_hessian.cpp`; both apply cleanly. RKS and UKS hybrids build J and
full-range K in one traversal. J and K stay separate and unscaled, so each call site
still applies its own exchange factor. The RKS orbital Hessian folds them into one
channel. Short-range exchange keeps its own pass.

- **Gates:** hybrid KS energies, gradients, SOSCF and stability for RKS and UKS, with
  and without symmetry; and under MPI `water_b3lyp_631gd_auto_direct_mpi_smoke` (RKS)
  and `water_cation_uks_wb97mv_mpi_smoke` (UKS).
- **Mutation:** halve one spin's exchange; a UKS case must fail.

## Step 4 — B1 for the UKS double-hybrid response

The branch's change to `src/dft/udh_ks_response.cpp` no longer applies and should be
rewritten, not merged. Since then the operator gained fitted J/K (#285), and #304 wraps
its XC part to sum over MPI ranks.

- Build J and both spins' K in one `_compute_2e_fock_batch` pass, on the direct route
  only. Under RI-JK, keep the fitted J and K.
- Apply the XC kernel once to both spins instead of once per spin. Go through `op.xc`,
  so #304's rank reduction still applies.
- Keep `apply_channels` as it is: tests use it as the reference.
- **Measure first.** Conventional UKS gradients spend much of their time elsewhere. If
  the response is under about 10 % of a CH3 / cc-pVDZ gradient, stop here.
- **Gates:** `planck-udh-ks-response`, comparing `apply` with `apply_channels`; the UKS
  double-hybrid gradient cases; and their MPI cases.

## Step 5 — D2, safer form (optional)

`94bb2a833` does two separate things to `cc_gemm_contract`
(`src/post_hf/cc/gemm_contract.h`):

1. It detects contiguous operands without building offset lists, and reuses its
   scratch. **Port this.**
2. It issues one large BLAS product from serial code. **Do not port this.** On Linux,
   OpenMP OpenBLAS threads such a product by `OMP_NUM_THREADS`, and its threaded and
   serial drivers can round differently. That made CASSCF energies differ between 1
   and 4 threads (R11 in `docs/INFRASTRUCTURE_HANDOFF.md`). No CC case compares thread
   counts, so CI would not notice.

The safer form keeps Planck's own loops. It matches the original on the water dimer and
gives up most of the gain on runs under half a second.

- **Gates:** `planck-cc-gemm-contract`, the CC cases, and a new CCSD(T) pair at 1 and 4
  threads, compared at zero tolerance on Linux.
- **Check memory.** The reused scratch stays allocated at the size of the last product.
  Compare peak memory on the water dimer (1.43 GB before) and drop the reuse if it
  grew.
- **Cost:** every generated CC kernel recompiles.
- If the large product is wanted later, for CCSD(T) speed (Open Work §3), settle the
  thread-count question first.

## Before the branch merges

- Merge `devel` in once #304 has landed.
- Compare old and new results on the inputs each step touches: serial, and at 1 and 4
  threads.
- Run the whole regression manifest, the unit tests and the MPI cases.
- Record the gains in `vault/Status/Completion.md`, and remove the pieces from Open
  Work.

Then `optimization` can be deleted.
