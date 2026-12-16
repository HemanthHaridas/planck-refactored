# Planck Performance Optimization Investigations

This document tracks performance investigations across the `planck-refactored` codebase. Every optimization strictly preserves the underlying quantum-chemical physics and numerical outputs, is benchmarked before and after on Release builds (`-O3 -DNDEBUG -DEIGEN_USE_BLAS -DEIGEN_DONT_PARALLELIZE -DUSE_OPENMP`, Apple Accelerate BLAS, `OMP_NUM_THREADS=4`), and is verified against the test suite.

---

## Summary of Implemented & Benchmarked Optimizations

| # | Subsystem | Target | Baseline | Optimized | Speedup | Numerical Check |
|---|-----------|--------|----------|-----------|---------|-----------------|
| 1a | Post-HF / MP2 | `rmp2_make_rdm2(..., ao_repr=true)` (`nao=14`) | 1603.63 ms | 0.195 ms | **8,224x** | `chk=472.569` (exact) |
| 1b | Post-HF / MP2 | `rmp2_gamma1_intermediates` (`nocc=12, nvirt=36`) | 3.332 ms | 0.212 ms | **15.7x** | `chk=358.313` (exact) |
| 2 | Post-HF / Transforms | `transform_eri` (`nb=36, 10x26x10x26`) | 4.248 ms | 2.287 ms | **1.86x** | `chk=100.061` (exact) |
| 3a | Integrals / OS Fock | `ObaraSaika::_compute_fock_rhf` (`nb=48`) | 2.001 ms | 0.776 ms | **2.58x** | `chk=2.20615` (exact) |
| 3b | Integrals / OS Fock | `ObaraSaika::_compute_fock_uhf` (`nb=48`) | 1.685 ms | 0.965 ms | **1.75x** | `chk=-86.5538` (exact) |
| 3c | Integrals + SCF (E2E) | Ethanol RHF/6-31G* Conventional OS | 0.446 s | 0.327 s | **1.36x** | `E=-154.0705214742` Ha |
| 3d | Integrals + SCF (E2E) | Ethanol RHF/6-31G* Conventional HGP | 0.413 s | 0.302 s | **1.37x** | `E=-154.0705214742` Ha |
| 4 | Post-HF / RI | `build_ri_mo_block` (`nb=48, nfit=120, 12x36`) | 29.689 ms | 0.151 ms | **196.6x** | `chk=35.6888` (exact) |
| 5 | DFT / Response (E2E) | Ethanol RKS PBE/6-31G* SOSCF (`grid coarse`) | 8.320 s | 2.569 s | **3.24x** | Identical SOSCF trace |
| 6a | DFT / Grid Gradient | `becke_partition_owner_derivatives` (`natoms=12, npts=2000`) | 4.262 ms | 3.456 ms | **1.23x** | `chk=-3.68598` (exact) |
| 6b | DFT / Gradient (E2E) | Ethanol RKS PBE/6-31G* Analytic Gradient (`grid fine`) | 1.873 s | 1.628 s | **1.15x** | Identical gradient |
| 8 | Post-HF / RCCSD | `H2O / cc-pvdz` RCCSD (`0.95s -> 0.026s/iter`) | 13.349 s | 0.418 s | **31.9x** | `E=-76.2400830689` Ha |
| 9 | Post-HF / RCCSDT | `planck-cc-residual-validation` (`tensor_backend.cpp`) | 47.27 s | 19.89 s | **2.38x** | 100% passed |
| 10–12 | DFT + CI | `planck-regression-smoke` (DH XC-II, AO grid, TDDFT, CI) | 26.70 s | 16.58 s | **1.61x** | 100% passed |

*(Note: SCF DIIS `O(nb^3)` GEMM halving and `V_pcm` guard in `src/scf/scf.cpp` are included in the E2E `0.446s -> 0.327s` and `0.413s -> 0.302s` SCF benchmarks; `ks_matrix.cpp` scratch hoisting is included in the E2E DFT benchmarks.)*

---

## Investigation 1: $O(N^8)$ 2-RDM AO Transform & 5-Nested 1-RDM Loops in RMP2

### Issue
In `src/post_hf/mp2_rmp2.cpp`:
1. `HartreeFock::Correlation::rmp2_make_rdm2(result, ao_repr=true)` (lines 260-277) transformed the 4-index MO 2-RDM `dm2[p,q,r,s]` into the AO basis using an 8-nested scalar loop (`mu, nu, la, si, p, q, r, s`), giving $O(N_{\text{ao}}^4 N_{\text{mo}}^4)$ complexity with no BLAS and no OpenMP. Even for `nao=14`, this took **1.60 seconds**.
2. `HartreeFock::Correlation::rmp2_gamma1_intermediates` (lines 157-176) evaluated `dvv(a, b)` and `doo(j, k)` via 5-nested scalar loops over `(i, j, a, b, c)` and `(i, j, a, b, k)`.

### Optimization Tried
1. Factored `rmp2_make_rdm2(..., ao_repr=true)` into four sequential quarter-transformations using `Eigen::Map` over row-major slabs (`T1 = C * dm2`, `T2_mu = C * T1_mu`, `T3_mn = C * T2_mn`, `ao = T3 * C.transpose()`), reducing asymptotic complexity from $O(N^8)$ to $O(N^5)$ and routing directly to BLAS3 `dgemm` via `EIGEN_USE_BLAS`.
2. In `rmp2_gamma1_intermediates`, precomputed `theta(i, j, c, b) = 2 * t(i, j, c, b) - t(i, j, b, c)` once and expressed `dvv = T^T * theta` as a single `nvirt x (nocc^2 * nvirt)` BLAS3 DGEMM and `doo` as `nocc` BLAS3 DGEMMs `T_i * theta_i^T`.

### Blast Radius
- **Files modified:** `src/post_hf/mp2_rmp2.cpp`.
- **Callers affected:** `rmp2_make_rdm2(..., ao_repr=true)` and `rmp2_gamma1_intermediates` (used by `rmp2_make_rdm1` and MP2 analytic gradients).
- **Risk:** Very low; pure algebraic refactoring of dense contractions.

### Lessons Learned
- Leaving an $O(N^8)$ contraction in a helper function makes AO-basis 2-RDM export unusable beyond ~12 basis functions. Factoring into quarter-transforms with `Eigen::Map<RowMajor>` gave an **8,224x** speedup at `nao=14` with identical checksum (`472.569`).
- Precomputing the spin-adapted `theta = 2T - T^T` buffer once lets both `dvv` and `doo` use contiguous BLAS3 `dgemm` without strided indexing (**15.7x** speedup).

---

## Investigation 2: Scalar 4-Nested Loops & Repeated OpenMP Regions in `transform_eri`

### Issue
In `src/post_hf/integrals.cpp` (`HartreeFock::Correlation::transform_eri`, lines 113-183), Quarters 2, 3, and 4 inside the `for (i = 0; i < n1; ++i)` loop were written as 4-nested scalar loops wrapped in separate `#pragma omp parallel for collapse(2)` regions. Quarter 4 also performed read-modify-write accumulation on `out[a, j, b]` in the innermost `sig` loop, and `n1/n2/n3/n4 == 0` was not guarded.

### Optimization Tried
- Replaced Quarters 2, 3, and 4 with `Eigen::Map<RowMat>` BLAS3 `dgemm` calls:
  - Quarter 2: `T2_mat.noalias() = C2.transpose() * T1_mat` (`(n2 x nb) * (nb x nb^2)`)
  - Quarter 3: `T3_a.noalias() = C3.transpose() * T2_a` (`(n3 x nb) * (nb x nb)` per `a`)
  - Quarter 4: `out_i.noalias() = T3_mat * C4` (`((n2 * n3) x nb) * (nb x n4)`)
- Added an early return when any dimension is zero.

### Blast Radius
- **Files modified:** `src/post_hf/integrals.cpp`.
- **Callers affected:** All conventional post-HF modules (MP2, CC, CASSCF, TDDFT exchange, SCF stability).
- **Risk:** Low; Quarter 1 was kept as its existing unit-stride OpenMP loop to preserve memory footprint and cache behavior.

### Lessons Learned
- Eliminating 3 OpenMP fork-join barriers per `i` and routing Quarters 2–4 to Apple Accelerate `dgemm` improved `transform_eri` (`nb=36, 10x26x10x26`) from **4.248 ms** to **2.287 ms** (**1.86x**), with exact checksum match (`100.061`).
- Note that `EIGEN_DONT_PARALLELIZE` is enabled globally in CMake because `EIGEN_USE_BLAS` delegates matrix products to Accelerate, which avoids OpenMP oversubscription.

---

## Investigation 3: Conventional Fock False Sharing & Inner-Loop `ShellPair` Construction

### Issue
1. **`ObaraSaika::_compute_fock_rhf` & `_compute_fock_uhf` (`src/integrals/os.cpp:3427-3480`):** Accumulated `G(mu, nu) += ...` directly into the column-major `Eigen::MatrixXd` inside the innermost `sig` loop while parallelizing over `mu`, causing $O(N^4)$ read-modify-write stores and false sharing across adjacent `mu` threads on 64-byte cache lines. Furthermore, `density(lam, sig)` was read at stride `nb` in the innermost `sig` loop.
2. **Inner-loop `ShellPair` construction (`src/integrals/os.cpp:3337, 3374`, `src/integrals/rys.cpp:1462-1463`):** `build_eri_tensor_shellwise` and `RysQuad::_compute_2e_auto` constructed `ShellPair(cvA, cvB)` and `ShellPair(cvC, cvD)` inside the component quartet loops, triggering $O(N^4)$ `std::vector<PrimitivePair>` heap allocations and redundant `exp`/`pow`/`sqrt` evaluations even though `shell_pairs` already held all pairs.
3. **Eager `HoistedQuartet` setup before screening (`src/integrals/hgp.cpp:1119-1141, 1411-1414`):** `HeadGordonPople::_compute_2e` constructed `HoistedQuartet` (which eagerly built `normfree_view` and `ShellPair`s) before any Schwarz screening.
4. **Missing block-level Schwarz screening:** Conventional ERI builders in `os.cpp`, `rys.cpp`, and `hgp.cpp` lacked a `qmax[bra] * qmax[ket] < tol_eri` shell-block screen.

### Optimization Tried
1. In `_compute_fock_rhf` / `_compute_fock_uhf`, transposed `density` (`Pt, Pa, Pb`) once (`O(nb^2)`) so `D_T(sig, lam)` streams at unit stride in `sig`, accumulated into register scalars (`acc`, `acc_a`, `acc_b`) with `#pragma omp simd reduction(...)`, and wrote `G(mu, nu)` once outside the `lam, sig` loops.
2. Precomputed an `O(1)` `pair_of[i * nb + j]` lookup table from `shell_pairs` and a per-group-pair `qmax` Schwarz bound in `os.cpp` and `rys.cpp`.
3. Deferred `nfA..nfD` and `spAB/spCD` construction in `HoistedQuartet` (`hgp.cpp`) into `prepare()` (using `std::optional<ShellPair>`) and added `qmax` block-level Schwarz screening before constructing `HoistedQuartet`.

### Blast Radius
- **Files modified:** `src/integrals/os.cpp`, `src/integrals/rys.cpp`, `src/integrals/hgp.cpp`.
- **Callers affected:** All conventional SCF runs (`SCFMode::Conventional`, or `Auto` below threshold) and conventional post-HF ERI builds.
- **Risk:** Low; verified with `planck-eri-engine-validation` and end-to-end SCF energy comparisons.

### Lessons Learned
- During implementation, `Q` in `os.cpp` was an `Eigen::MatrixXd` (`Q(i, j)`), whereas `Q` in `rys.cpp` and `hgp.cpp` was a flat `std::vector<double>` (`Q[i * nb + j]`). Checking parameter types across sibling engines prevented a subtle mismatch.
- Transposing the density matrix once + register accumulation + `#pragma omp simd` gave **2.58x** speedup on `_compute_fock_rhf` (`2.001 ms -> 0.776 ms`) and **1.75x** on `_compute_fock_uhf` (`1.685 ms -> 0.965 ms`), and the combined ERI + SCF optimizations sped up end-to-end ethanol RHF/6-31G* conventional SCF by **1.36x** (OS) and **1.37x** (HGP).

---

## Investigation 4: Redundant `O(nb^3)` Matrix Multiplications in SCF DIIS

### Issue
In `src/scf/scf.cpp` (`run_rhf:787`, `run_uhf:1391-1392`, `run_rohf:2166`), the Pulay DIIS error matrix was evaluated as `X.transpose() * (F * P * S - S * P * F) * X`, performing 4 `O(nb^3)` matrix multiplications per spin channel per SCF iteration. Additionally, `run_rhf` allocated and zeroed `V_pcm = Eigen::MatrixXd::Zero(nbasis, nbasis)` and created a separate `F_gas` copy on every iteration even when PCM was disabled.

### Optimization Tried
- Exploited symmetry of `F`, `P`, and `S`: `X^T (S P F) X = (X^T (F P S) X)^T`, replacing the expression with `e_half = X.transpose() * (F * P * S) * X; e = e_half - e_half.transpose();` (halving the `O(nb^3)` GEMMs).
- Eliminated `V_pcm` and `F_gas` allocations in `run_rhf` when `pcm == nullptr || !pcm->enabled()`.

### Blast Radius
- **Files modified:** `src/scf/scf.cpp`.
- **Callers affected:** All RHF, UHF, and ROHF SCF runs using DIIS.
- **Risk:** Very low; mathematically identical for symmetric `F, P, S`.

### Lessons Learned
- Exploiting matrix symmetry in `FPS - SPF` is a 2-line change that halves the $O(N^3)$ DIIS error cost every SCF iteration with zero numerical drift.

---

## Investigation 5: Per-Iteration XC Kernel Recomputation in RKS/UDH Response Solvers

### Issue
In `src/dft/ks_orbital_hessian.cpp:104-117` (`build_ks_orbital_hessian_op`) and `src/dft/udh_ks_response.cpp:165-174` (`make_udh_ks_response_operator`), the iterative solver operator lambda called `compute_analytic_xc_hessian_vector_product` / `compute_analytic_xc_hessian_vector_product_polarized` on **every** GMRES/CPHF/Z-vector iteration. Each call recomputed `evaluate_density_on_grid` for the fixed ground-state density, re-evaluated all LibXC `exc_vxc` and `fxc` derivatives, and (for RKS) ran a serial point-by-point loop with per-point `Eigen::VectorXd projected` heap allocations.

### Optimization Tried
- Precomputed `prepare_rks_xc_kernel(...)` (or `prepare_uks_xc_kernel(...)` for meta-GGA RKS and for UDH) **once** before returning the operator lambda, and called `kernel->apply(...)` inside the iterative lambda.

### Blast Radius
- **Files modified:** `src/dft/ks_orbital_hessian.cpp`, `src/dft/udh_ks_response.cpp`.
- **Callers affected:** RKS SOSCF, RKS CPHF/CPKS, DH Z-vector, and UDH response solvers.
- **Risk:** Low; `RKSXCKernel` and `UKSXCKernel` were already battle-tested in `ks_orbital_hessian.cpp` (UKS path) and `tddft.cpp`. Special care was taken to preserve the meta-GGA RKS fallback to `UKSXCKernel(0.5 * P, 0.5 * P)`.

### Lessons Learned
- On ethanol PBE/6-31G* with `scf_soscf_cycles 10`, SOSCF executes ~66 orbital Hessian-vector products across 10 macro-iterations. With `grid fine`, the baseline appeared "hung" (>7.5 minutes) due to 66 redundant serial grid+LibXC passes; even on `grid coarse`, caching the XC kernel reduced end-to-end wall time from **8.320 s** to **2.569 s** (**3.24x speedup**) with identical SOSCF convergence history.

---

## Investigation 6: Per-Point Allocations & $O(N_{\text{atoms}}^2)$ Pair Recomputation in Becke Derivatives & `ks_matrix.cpp`

### Issue
1. **`becke_partition_owner_derivatives` (`src/dft/dft_gradient.cpp:213-359`):** At every grid point `ip`, allocated `downer` and `dsum` (`Eigen::MatrixXd::Zero(natoms, 3)`), recomputed `dpi`/`di`/`ui` $O(N_{\text{atoms}}^2)$ times instead of $O(N_{\text{atoms}})$ times, and recomputed loop-invariant interatomic geometry (`Rij`, `eij`, `treutler_becke_adjustment(Z_i, Z_j)`) for all $N_{\text{atoms}}(N_{\text{atoms}}-1)/2$ pairs.
2. **`accumulate_block` (`src/dft/ks_matrix.cpp:81-133`):** Allocated `Eigen::VectorXd a0(n)`, `ck(n)`, `t(n)` on the heap for every 128-point block and spin channel, and omitted `noalias()` on `A = a0.asDiagonal() * phi`.

### Optimization Tried
1. Hoisted `downer`, `dsum`, `di`, `ui`, and a geometry-keyed `thread_local` interatomic pair table (`Rij`, `inv_Rij`, `eij`, `aij`) into `thread_local Scratch` in `becke_partition_owner_derivatives`, and computed `di`/`ui` in a single $O(N_{\text{atoms}})$ pass.
2. Hoisted `a0`, `ck`, `t` into `thread_local` scratch vectors in `ks_matrix.cpp:accumulate_block` and used `A.noalias() = ...`.

### Blast Radius
- **Files modified:** `src/dft/dft_gradient.cpp`, `src/dft/ks_matrix.cpp`.
- **Callers affected:** All DFT/DH nuclear gradients (`xc_nuclear_gradient`, `dh_pt2_gradient`) and all KS matrix assemblies.
- **Risk:** Low; the geometry cache in `becke_partition_owner_derivatives` compares `cached_coords == coordinates && cached_Z == atomic_numbers`, so geometry optimization steps safely invalidate the cache.

### Lessons Learned
- Keying a `thread_local` geometry cache on coordinate values rather than pointer addresses is essential in optimization/frequency drivers where `mol._standard` may be mutated in place.
- Microbenchmarking `becke_partition_owner_derivatives` (`natoms=12, npts=2000`) showed a **1.23x** speedup (`4.262 ms -> 3.456 ms`), contributing to a **1.15x** end-to-end speedup on ethanol PBE/6-31G* analytic gradient (`1.873 s -> 1.628 s`).

---

## Investigation 7: 5-Nested Scalar Loop & Per-Pair Allocations in `build_ri_mo_block`

### Issue
In `src/post_hf/ri/ri_eri.cpp:2901-2947` (`HartreeFock::Correlation::RI::build_ri_mo_block`), the AO-to-MO transformation of 3-center RI factors `B_{(mu,nu),Q}` ran as a serial 5-nested loop over `(mu, nu, i, a, Q)`, heap-allocating 5 `Eigen::RowVectorXd` temporaries per `(mu, nu)` pair and updating `b_pq.row(ia)` with non-unit stride.

### Optimization Tried
- Precomputed the MPI-owned `(mu, nu, pair_row)` list once, then parallelized over auxiliary index `Q` (`#pragma omp parallel for schedule(static)`). Each thread unpacks `pair_factors.col(Q)` into a symmetric `nb x nb` matrix `B_Q` and executes two BLAS3 `dgemm`s (`half = C_row^T * B_Q`, `out_q = half * C_col`) directly into `b_pq.col(Q)` via `Eigen::Map<RowMajor>`.

### Blast Radius
- **Files modified:** `src/post_hf/ri/ri_eri.cpp`.
- **Callers affected:** `transform_eri_ri`, `transform_eri_active_cache_ri`, RI-MP2, RI-CC, and RI-CASSCF.
- **Risk:** Low; preserves MPI pair-striping (`stripe.owns(pair_row)`) and `sum_over_ranks(b_pq)`.

### Lessons Learned
- Unpacking the symmetric 3-center slice per `Q` into `B_Q(nb, nb)` trades a tiny $O(N_{\text{ao}}^2)$ unpack for two contiguous BLAS3 `dgemm`s and embarrassingly parallel `Q` threading, yielding a **196.6x** speedup (`29.689 ms -> 0.151 ms`) with exact checksum (`35.6888`).

---

## Investigation 8: 6-Nested Scalar Loops in RCCSD `build_intermediates` & `build_residuals`

### Issue
In `src/post_hf/cc/ccsd.cpp:258-444`, `build_intermediates` and `build_residuals` evaluated all $O(N_o^2 N_v^4)$ (`wabef`, `tau*wabef`), $O(N_o^3 N_v^3)$ (`wmbej`, `t2*wmbej`, `t1*t1*ovov`), and $O(N_o^4 N_v^2)$ (`wmnij`, `tau*wmnij`) contractions as serial 5- and 6-nested scalar loops. On `H2O / cc-pvdz` (`nocc=10, nvirt=38`), each RCCSD iteration took **0.95 s** (**13.35 s** total vs **0.04 s** in PySCF).

### Optimization Tried
Replaced the contractions with `Eigen::Map<RowMajor>` BLAS3 `dgemm` calls (directly in-place for `oovv*tau`, `tau^T*oovv`, `wmnij^T*tau`, `tau*wabef^T`, `t2*fae2^T`, `fmi2^T*t2`, `ovvv*t1^T`, and with minimal contiguous permutation buffers for `t2*wmbej` and `t1*t1*ovov`).

### Blast Radius
- **Files modified:** `src/post_hf/cc/ccsd.cpp`.
- **Callers affected:** All spin-orbital RCCSD runs.
- **Risk:** Low; verified against PySCF (`|dE| = 4.95e-10 Eh` on `H2O / cc-pvdz`) and `planck-cc-tensor-validation`.

### Lessons Learned
- Replacing scalar 6-nested loops with BLAS3 `dgemm` cut `H2O / cc-pvdz` RCCSD from **0.950 s/iter** to **0.026 s/iter** (**36.5x** per-iteration, **31.9x** end-to-end: `13.349 s -> 0.418 s`) with identical 14-iteration convergence.

---

## Investigation 9: Scalar 5- and 8-Nested Loops in `tensor_backend.cpp`

### Issue
In `src/post_hf/cc/tensor_backend.cpp`, `build_dressed_spin_orbital_system` (`lines 790-838`) used four sequential serial 5-nested scalar loops for the $T_1$-dressed ERI transform, and `build_dressed_triples_residual` (`lines 1794-1897`) ran a serial 8-nested loop for all triples residual contractions, including the $O(N_o^3 N_v^5)$ `w_vvvv * t3` and $O(N_o^5 N_v^3)$ `w_oooo * t3` terms.

### Optimization Tried
- Converted all 4 stages of `build_dressed_spin_orbital_system` to `Eigen::Map<RowMajor>` BLAS3 `dgemm`s.
- In `build_dressed_triples_residual`, evaluated `w_oooo * t3` as a single BLAS3 `dgemm`, parallelized the `(i, j, k)` loop with `#pragma omp parallel for collapse(3) schedule(static)`, and evaluated all three `w_vvvv * t3` terms per `(i, j, k)` via BLAS3 `dgemm`.

### Blast Radius
- **Files modified:** `src/post_hf/cc/tensor_backend.cpp`.
- **Callers affected:** `TensorProduction` RCCSDT (`run_tensor_rccsdt`) and residual validation tests.
- **Risk:** Low; verified with `planck-cc-tensor-validation` and `planck-cc-residual-validation`.

### Lessons Learned
- `planck-cc-residual-validation` dropped from **47.27 s** to **19.89 s** (**2.38x speedup**) while passing all residual equivalence checks.

---

## Investigation 10: $O(N_{\text{pts}} N_{\text{ao}}^2)$ Scalar Loops in DH-PT2 XC-II Gradients

### Issue
In `src/dft/dh_pt2_gradient.cpp` (`build_dh_eq33_xc_fixed_density_gradient`, `build_dh_eq33_xc_lda_difference_ao_gradient`, `build_dh_eq33_xc_gga_difference_ao_gradient`), serial `for (p = 0..npts)` loops called `drho_channel` and `dg_axis_spin` for every `(p, atom, q)`, performing $O(N_{\text{pts}} N_{\text{ao}}^2)$ scalar strided work.

### Optimization Tried
Precomputed `P_phi = ao.values * P_sym` (and `P_gx/y/z` for GGA) once via BLAS3 `dgemm` and parallelized the `p` loops with OpenMP using deterministic per-thread `local_grads` accumulation summed in thread order.

### Blast Radius
- **Files modified:** `src/dft/dh_pt2_gradient.cpp`.
- **Callers affected:** Double-hybrid analytic nuclear gradients (LDA and GGA).
- **Risk:** Low; verified with all 6 `planck-dh-*` and `planck-udh-xc-ii-*` tests passing.

### Lessons Learned
- Factoring the `P_sym` contraction out of the grid loop into 1–4 BLAS3 `dgemm`s eliminates an entire $N_{\text{ao}}$ factor from the inner loop and makes the grid loop trivially OpenMP-parallel.

---

## Investigation 11: Two-Pass AO Grid Evaluation & TDDFT Single-Trial Kernel Calls

### Issue
1. **`src/dft/ao_grid.h:482-548` (`evaluate_screened_ao_basis_on_grid`):** Pass 1 evaluated all AOs on every 128-point block, tested `max(|v|, |grad|) > tolerance`, discarded the computed values, and Pass 2 re-evaluated all kept AOs from scratch, copying `points` in both passes.
2. **`src/dft/tddft.cpp:509-540`:** Called `UKSXCKernel::apply(...)` one `(j, b)` transition density at a time instead of `UKSXCKernel::apply_batch(...)`.

### Optimization Tried
1. Stored kept `(v, gx, gy, gz)` columns during Pass 1 in per-block buffers and copied them into `S.buffer` without Pass 2; changed `grid_points` to `Eigen::Ref<const Eigen::MatrixXd>` to avoid per-block copies.
2. Batched up to 64 `(alpha, beta)` transition densities per `UKSXCKernel::apply_batch` call in `tddft.cpp`.

### Blast Radius
- **Files modified:** `src/dft/ao_grid.h`, `src/dft/tddft.cpp`.
- **Callers affected:** All screened DFT grid setups and UKS TDDFT XC kernel assembly.
- **Risk:** Low; verified with `planck-dft-grid-invariants`, `planck-dft-ks-response`, `planck-udh-ks-response`, and `planck-regression-smoke`.

### Lessons Learned
- Eliminating Pass 2 in `evaluate_screened_ao_basis_on_grid` removes half of all AO evaluations and `exp()` calls with zero change to the resulting `ScreenedAOGrid`.

---

## Investigation 12: Per-Ket Heap Allocations & Redundant `slater_condon_element` in CI Sigma Build

### Issue
In `src/post_hf/ci/ci.cpp:554-690` (`apply_ci_hamiltonian`), every ket `j` heap-allocated two `std::vector<int>`s via `occupied_orbitals`, and every same-spin and mixed-spin double excitation called `slater_condon_element` (which re-ran `popcount`, `get_excitation`, and `parity_between` despite `(q1, q2, p1, p2)` and `phase` already being known at the call site).

### Optimization Tried
Replaced `occupied_orbitals` with stack-allocated `std::array<int, 64>` bit-scans, hoisted outer annihilation/creation operators out of inner orbital loops, and computed `hij` directly from `phase * g_act(...)` via `accumulate_known`.

### Blast Radius
- **Files modified:** `src/post_hf/ci/ci.cpp`.
- **Callers affected:** FCI/RASCI Davidson iterations and CASSCF CI solves.
- **Risk:** Low; verified with `planck-casscf-internal` and `planck-regression-smoke` (`26.70 s -> 16.58 s`).

### Lessons Learned
- `FermionOpResult` stores `.phase` (not `.sign`), matching `slater_condon_element`'s `double_parity` convention directly when orbitals are annihilated/created in ascending order.

---

## Verification

- **Targeted unit/validation tests:** `planck-eri-engine-validation`, `planck-udh-ks-response`, `planck-dft-ks-response`, `planck-dft-xc-gradient-threads`, `planck-dft-analytic-hessian-production`, `planck-dft-grid-invariants`, `planck-cc-tensor-validation`, `planck-cc-residual-validation`, `planck-casscf-internal`, all 6 `planck-dh-*` / `planck-udh-xc-ii-*` tests, and `planck-regression-smoke` (`26.70 s -> 16.58 s`) all passed after their respective edits.
- **Full CTest suite (after Investigations 1–7):** `103/104` CTest targets passed; in `#98 (planck-regression-extended)`, `395/423` cases passed (`26` `*_mpi_*` cases blocked by sandbox `MPI_Init` and `2` pre-existing `rccsdt_sto3g` log-string mismatches).
- **Numerical invariance:** All microbenchmark checksums and end-to-end SCF/DFT/CC/CASSCF energies and gradients matched the baseline and PySCF references.
