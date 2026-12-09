# ERI / Fock BLAS-LAPACK Migration — Scope

Status: **scope; B0 (pair factors), B1 and B2 landed.** B0 2026-11-16 (as
`docs/RI_JK_ROUTINE.md` step 11, which has the measurements), B2 2026-11-17,
B1 2026-12-04 (below). Open: B0's per-call `B_Q` unpack, and B3 (deferred).
In-flight work, so this file is allowed to be scope-shaped; rewrite it as an
answer when the work lands.

**Question:** Would routing the ERI and Fock builds through BLAS/LAPACK make
them faster, and where?

## Short answer

No for the ERI kernels and for the dense Fock builds Planck runs by default.
Yes for the RI-JK Fock build, though the largest win there does not involve
BLAS at all. In priority order:

| step | change | measured lever | needs BLAS? |
|---|---|---|---|
| B0 | Cache the RI pair factors and the unpacked `B_Q` once per geometry | **61 % + 8 %** of RI-JK Fock time is rebuilding them twice per iteration | no — **done** for the pair factors (2026-11-16); `B_Q` still unpacked per call |
| B1 | `EIGEN_USE_BLAS` on the required BLAS (`PLANCK_EIGEN_BLAS`, default on) | RI-JK SCF **1.6×**, CCSD iteration **1.4×** end to end | yes — **done** (2026-12-04) |
| B2 | RI-K from a low-rank factor of `D` | **4.4–4.8×** serial on RI-K | no — **done** (2026-11-17) |
| B3 | LAPACK `dsyevd` wrapper for SCF diagonalization | 2.5–7× at n ≥ 300, but diag is **0.08 %** of an iteration today | yes |

The ERI kernels, direct-SCF digestion, the conventional `nb⁴` contraction and
the Cartesian-to-spherical transform were each measured and gain nothing. See
"Ruled out" below.

## Measurements

Machine: Apple M3 (4P + 4E), macOS, `build-full` (g++-15, `-O3`, OpenMP),
Accelerate. Microbenchmarks live in the session scratchpad and are not committed.
They are reproducible from the shapes given below.

### Where an SCF iteration goes (`PLANCK_PHASE_TIMING=1`, 4 threads)

| case | mode | fock | diis | diag |
|---|---|---|---|---|
| 8 H2O / 6-31G (nb 104) | direct | 0.888 s | 0.0005 s | 0.0007 s |
| 4 H2O / 6-31G* (nb 76) | direct | 0.743 s | 0.0003 s | 0.0003 s |
| 4 H2O / 6-31G* + `scf_ri_jk` | RI-JK | 0.062 s | 0.0002 s | 0.0003 s |
| 10 H2O / 6-31G* + `scf_ri_jk`, 1 thread | RI-JK | 2.14 s | 0.003 s | 0.004 s |

The Fock build is >99 % of every iteration, so diagonalization (B3) cannot
matter until nb is in the thousands. `docs/HPC_MPI.md` §5 already expects the
replicated diag to become relevant only near nb ≈ 2000.

### Inside the RI-JK Fock build (`sample`, 10 H2O / 6-31G*, 1 thread)

| inclusive share | what |
|---|---|
| **~61 %** | `build_ri_pair_factors`, called twice per iteration: once via `build_ri_3index_unpacked`, once via `build_ri_j` |
| ~29 % | `build_ri_k`, the `naux × 2` nb³ GEMMs |
| ~8 % | `build_ri_3index_unpacked`, the copy itself |
| ~1.5 % | `build_ri_j` arithmetic |

`build_ri_pair_factors` (`src/post_hf/ri/ri_eri.cpp`) computes `j3c · Lᵀ`, or
a triangular solve. That is density-independent, but it is recomputed on every
call, and there are 8 call sites. It is the single largest item in RI-JK, and
removing it needs no BLAS.

### RI-K GEMM shape: `K += (B_Q D) B_Qᵀ` over Q (naux = 3 nb, nocc = nb/5)

| nb | threads | Eigen (D) | Accelerate (D) | Eigen (C_occ) |
|---|---|---|---|---|
| 150 | 1 | 0.158 s | 0.025 s (**6.3×**) | 0.036 s (4.4×) |
| 300 | 1 | 2.405 s | 0.308 s (**7.8×**) | 0.502 s (4.8×) |
| 150 | 4 | 0.128 s | 0.027 s (4.8×) | 0.086 s (1.5×) |
| 300 | 4 | 1.296 s | 0.301 s (4.3×) | 0.406 s (3.2×) |

Relative differences are below 4e-14. Accelerate times do not change with
thread count, because the AMX unit is shared per cluster, so the advantage
narrows as Eigen gains threads. B1 and B2 multiply.

### B1 after B2: Eigen vs `EIGEN_USE_BLAS` (Accelerate), 2026-12-04

The RI-K table above predates B2: since B2, RI-K multiplies `B_Q` by a
rank-`n_occ` factor `X`, so its GEMMs are `nb × nb × r`, not `nb³`. Measured
again on that shape and on the CC and DFT shapes, one source compiled with
and without `-DEIGEN_USE_BLAS` (g++-15 `-O3`, Accelerate). Planck builds with
`EIGEN_DONT_PARALLELIZE`, so its Eigen GEMMs are single-threaded and the
Eigen 1-thread column is the baseline; Accelerate times did not change with
OpenMP threads.

| shape | Eigen | Accelerate | |
|---|---|---|---|
| RI-K after B2, nb 150 / 300 (`r = nb/5`, `naux = 3 nb`) | 0.038 / 0.496 s | 0.012 / 0.102 s | 3.1× / 4.9× |
| CC ladder `o²×v² · v²×v²`, v = 50 / 60 | 0.033 / 0.070 s | 0.005 / 0.010 s | 6.5× / 6.9× |
| CC ring 1100³; o³v³-type 1000×500×500 | 0.064 / 0.015 s | 0.008 / 0.0012 s | 7.7× / 12× |
| DFT 128-point block, 76 / 200 AOs | 39 / 248 µs | 5.9 / 28 µs | 6.7× / 8.8× |
| 32³ | 1.60 µs | 0.32 µs | 5× |
| 10 × 10 × 100 (tiny CC block) | 0.59 µs | 0.97 µs | **0.6×, slower** |
| 256 × 128³ inside `omp parallel for`, 4 threads | 7.5 ms | 4.1 ms | 1.8× |

Inside parallel regions the gain narrows, because the threads share
Accelerate's matrix units (the AMX unit is per cluster). Every Accelerate
result above was bitwise identical at 1 and 4 OpenMP threads, including
products called from inside the parallel loop.

End to end, `build` (Eigen) against a `-DEIGEN_USE_BLAS` build of the same
commit, 4 threads, repeated runs:

| workload | Eigen | BLAS | |
|---|---|---|---|
| RI-JK RHF benzene / cc-pVTZ (`tests/benchmarks/ri/`) | 3.82–3.89 s | 2.39–2.40 s | **1.6×** |
| RCCSD(T) water dimer / cc-pVTZ (`tests/benchmarks/ccsd_t/`) | 37.4–38.7 s | 32.9–34.4 s | 1.12×; CCSD iteration 0.82 → 0.59 s (1.4×), (T) unchanged |
| RI-JK CAM-B3LYP benzene gradient / 6-31G\* | 5.49–5.64 s | 5.10–5.65 s | no measurable change |

- Peak memory is unchanged: 1230–1241 MB both ways on the RI-JK energy; the
  CCSD(T) run varies by ±300 MB between runs of either build.
- Energies equal to every printed digit; the CAM-B3LYP energy moves by
  5e-11 Eh.
- Why CC gains 1.4×, not the 6–12× of its isolated products: most CC
  products run inside the GEMM helper's OpenMP loops (above), and the rest
  of the residual is not GEMM. The gradient is dominated by derivative
  integrals and the grid.
- The 10 × 10 × 100 slowdown does not show in any end-to-end run.

### Eigensolver: Eigen `SelfAdjointEigenSolver` vs Accelerate `dsyevd`

| n | Eigen | dsyevd | |
|---|---|---|---|
| 100 | 0.0006 s | 0.0061 s | **0.1×, slower** |
| 300 | 0.0122 s | 0.0049 s | 2.5× |
| 1000 | 0.412 s | 0.075 s | 5.5× |
| 2000 | 3.42 s | 0.495 s | 6.9× |

So any wrapper needs a size cutoff (around n ≈ 200). Most `SelfAdjointEigenSolver`
calls are on small SAO blocks, and those must stay on Eigen.

### Determinism

Accelerate `dgemm` and `dsyevd` are **bitwise identical at
`VECLIB_MAXIMUM_THREADS` = 1/2/4/8** and across repeat runs (n = 700 hash
check), and at 1 and 4 OpenMP threads when called from inside a parallel loop
(2026-12-04). They are **not** bitwise equal to Eigen, so a BLAS build and an
Eigen build differ in the last digits. The `metric_close` references are fine
at their tolerances, but no cross-build `atol = 0.0` comparison can hold.
OpenBLAS/MKL thread-count invariance is **unmeasured** on this machine; CI
(Linux, OpenMP OpenBLAS) runs the thread-pair gates in a BLAS build since B1.

## Steps

### B0 — Cache the density-independent RI factors (no BLAS)

- Store `pair_factors` (and the unpacked `B_Q`, or have `build_ri_k` read the
  packed factors directly) on `Calculator` next to `_ri_j3c`, populated in the
  same `ensure_ri_3c_ready` call.
- **Invalidation is the risk.** `_ri_j3c` is cleared at
  `ri_eri.cpp:820` on geometry/basis change, and the RI-MP2 gradient work found
  that this cache's invalidation is load-bearing. The new cache must be cleared
  by the **same** statement, never by a parallel mechanism, or geomopt and
  frequency runs will silently reuse stale factors.
- Memory: unpacked `B` is `naux · nb²` doubles (10 H2O / 6-31G*: about 0.25 GB).
  If that is too much, keep only `pair_factors` cached and unpack per Q inside
  `build_ri_k`.
- Gate: same arithmetic, just hoisted, so energies must be **bitwise identical**
  to pre-B0. `planck-ri-jk-equivalence` must pass. **Add an RI-JK regression
  case**: none exists today (`scf_ri_jk` appears in no regression input). Add an
  RI-JK geomopt case too, because it is what exercises invalidation.
- Expected: about 3× on the RI-JK Fock build.

### B1 — Eigen products through BLAS — landed 2026-12-04

- **BLAS and LAPACK are required** by every Planck build
  (`find_package(BLAS/LAPACK REQUIRED)`; Accelerate on macOS, OpenBLAS in CI).
  Discovery remains required, while the current A1 dependency slice scopes
  linking to Eigen and D4 consumers. The requirement landed with D4
  (`docs/DISPERSION_D4.md`), whose EEQ charges need LAPACK, and settled the
  hermeticity question.
- `PLANCK_EIGEN_BLAS` (default **on**) adds `EIGEN_USE_BLAS` through the
  `planck_eigen` interface, alongside `EIGEN_DONT_PARALLELIZE`, so every
  Eigen consumer, the generated CC library included, agrees on Eigen's
  product path (mixing them would break the one-definition rule). `OFF`
  builds the pure-Eigen reference. Eigen declares its own BLAS prototypes, so
  `Accelerate.h` (which does not compile under g++-15) is never included.
  The interface replaces the original directory-wide definitions; its build
  qualification is tracked in [the A1 scope](BUILD_SHARED_OBJECTS_SCOPE.md).
- Every large Eigen product now goes to `dgemm`: RI-K, RI-MP2, the DFT
  AO-block products, and the CC GEMM helper (`cc_gemm_contract`), which is
  R3c in `docs/CCSD_T_SIZE_SCOPE.md`. No call site changed.
- **Linux threading.** The CC helper and the DFT blocks call products from
  inside `omp parallel for`. The default (pthreads) OpenBLAS would start its
  own threads there and oversubscribe the cores; the OpenMP build
  (`libopenblas-openmp-dev`, what CI installs) runs serially inside parallel
  regions.
- Measurements: "B1 after B2" above.
- Gates: core, extended and ctest in the BLAS build at existing tolerances,
  including the thread pairs `h2_fciqmc_threads1/4` and
  `n2_fciqmc_s5_threads1/4` and `planck-ri-jk-equivalence`. Nothing is
  re-pinned to a BLAS build; the Eigen build stays the reference. Results
  (Accelerate, 2026-12-04): ctest 98/98, core 297/297, extended 423 with the
  four known `*_rccsdt_sto3g` routing failures and two SA-CASSCF cases, both
  resolved without re-pinning:
  - `ethylene_casscf_sa2_sto3g` landed in a second local minimum, 3.5 mEh
    below the pin. PySCF confirms both minima (orbital kicks; neither is a
    saddle), and roundoff in the inexact first macro steps picks the basin,
    so the gate now accepts either (`metric_close_any`;
    `tests/benchmarks/casscf/pyscf_reference/pyscf_reference_energies.md`).
  - `water_casscf_sa2_sto3g` landed 1.9e-9 Eh from its pin, the same
    minimum: its 1e-9 tolerance was tighter than an SA gradient converged
    to 1e-5 guarantees, so it is now 1e-8.

  Both pass in the BLAS and the pure-Eigen build. The FCIQMC thread pairs
  pass on Accelerate; OpenBLAS is checked by CI.

### B2 — RI-K from a low-rank factor of D (no BLAS) — landed 2026-11-17

**Done differently from the plan.** The plan was a `C_occ` overload at the
SCF call sites, exact only for `D = C_occ C_occᵀ`. That breaks on the SCF's
own first iteration (`guess sad` passes the scaled raw SAD density, which is
not idempotent) and on `guess density` restarts, and by then five callers
(HF RHF/UHF/ROHF, KS RKS/UKS) would each have needed a fallback.

Instead `build_ri_k(D)` factors D itself: `D = X s Xᵀ` over the eigenvalues
above 1e-12 of the largest, then `K = Σ_Q (B_Q X) s (B_Q X)ᵀ`. An SCF density
has rank n_occ, so the SCF gets the `C_occ` cost; every other density
(SAD, CASSCF, response trials) stays exact and gets cheaper too. One
`nb³` eigensolve per call against `naux·nb³` saved. A density that is not
symmetric to 1e-12 keeps the dense form. No caller changed.

Measured: all 45 RI regression inputs give the same Eh energies, gradients,
geomopt steps, frequencies and stability eigenvalues as a fresh HEAD build to
every printed digit (only the kcal/mol column's last digit and two signed
zeros move). 16 H2O / 6-31G / def2-universal-JKFIT RHF, 4 threads: 42.0 →
26.2 s for the whole SCF, same 13 iterations and energy. All nine
`planck-ri-*` ctest gates pass.

### B3 — LAPACK eigensolver (low priority)

- One wrapper (`dsyevd`, size cutoff around 200, Eigen below it) at the
  SCF/orthogonalizer diagonalization sites only. `EIGEN_USE_LAPACKE` cannot be
  used because Accelerate ships no `lapacke.h`.
- Risk: eigenvector signs and rotations within degenerate subspaces differ from
  Eigen. Energies are unaffected, but MO-coefficient comparisons, irrep labeling
  of degenerate sets, and checkpoint-restart cases could move. Run the full
  symmetry and checkpoint ladders.
- Not worth doing until a run at nb ≳ 1000 shows diag in the phase timer.

## Ruled out (measured, do not revisit without new evidence)

- **ERI kernels (VRR / HRR / Boys).** They aren't GEMM-shaped, and they already
  run at about 85–95 % of peak IPC (`docs/ERI_PERFORMANCE_SCOPE.md`). BLAS has
  nothing to replace.
- **Direct-SCF Fock digestion** (`fock_accumulate.h`, `fused_fock.h`). Each
  quartet scatters into J/K with 1–9 component blocks on s/p bases, so a BLAS
  call's overhead exceeds the work. The direct build is also 99.8 % ERI
  evaluation, not digestion.
- **Conventional `_compute_fock_rhf`** (`os.cpp`). It's a bandwidth-bound GEMV
  over the stored tensor. Replacing it with two `dsymv`s ran 0.72× / 3.0× /
  1.03× at nb 40/70/100 on 1 thread and 1.69× / 0.93× / 0.79× on 4 threads, with
  no consistent win. The K half also needs a second, permuted `nb⁴` copy, and
  conventional mode is capped at nb ≤ 100 (`_threshold`), where one contraction
  takes about 0.04 s. The exception is **many densities at once** (CPHF,
  stability, response), which turns the GEMV into a GEMM. That is a separate
  question and is not scoped here.
- **Cartesian-to-spherical ERI transform as a dense `dgemm`.** It ran
  **0.14–0.62× (slower)**. `C` is only 2.5–4 % nonzero (block-diagonal per
  shell), and the existing `c == 0.0` skip loop already exploits that. A
  per-shell-block GEMM might pay, but the transform runs once per SCF.
