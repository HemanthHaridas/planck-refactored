# Where was Planck spending non-physics CPU time, and what closed the gap?

Answered 2026-12-16.

This document answers one architectural question across `planck-refactored`: where do Planck's integral, SCF, DFT, and post-HF pipelines spend CPU time on non-physics overhead—scalar nested loops where BLAS3 applies, per-point/per-iteration heap allocations, redundant kernel recomputation, and false-sharing memory layouts—and what is the measured gain when those bottlenecks are eliminated without altering the underlying physics?

## Answer

Almost all of the non-physics overhead came from four recurring patterns:

1. **Scalar tensor loops instead of BLAS3 `dgemm`.** Post-HF contractions in MP2 2-RDM (`O(N^8)`), MP2 1-RDM intermediates, `transform_eri`, RI MO blocks, RCCSD (`O(N_o^2 N_v^4)` / `O(N_o^3 N_v^3)`), and RCCSDT triples/dressing ran as serial 4- to 8-nested scalar loops instead of `Eigen::Map` matrix products routed to Accelerate BLAS.
2. **Per-iteration XC kernel and grid-point recomputation.** RKS/UDH orbital-Hessian and response operators recomputed the ground-state density and LibXC `vxc`/`fxc` on every GMRES iteration, `evaluate_screened_ao_basis_on_grid` evaluated every AO twice, and `becke_partition_owner_derivatives` recomputed $O(N_{\text{atoms}}^2)$ pair geometry at every grid point.
3. **Inner-loop allocations and false sharing.** Conventional ERI builders constructed `ShellPair` objects inside component loops (before Schwarz screening in HGP), `_compute_fock_rhf`/`_compute_fock_uhf` accumulated directly into column-major `G(mu, nu)` across adjacent `mu` threads, and CI sigma-vector builds heap-allocated `std::vector<int>`s per ket.
4. **Redundant algebraic work.** SCF DIIS evaluated both `F*P*S` and `S*P*F` instead of exploiting symmetry (`(F*P*S)^T`), and TDDFT invoked `UKSXCKernel::apply` one transition density at a time instead of `apply_batch`.

**Measured impact** (Release `-O3 -DNDEBUG -DEIGEN_USE_BLAS -DUSE_OPENMP`, Apple Accelerate, `OMP_NUM_THREADS=4`):

| Subsystem | Benchmark | Before | After | Speedup | Numerical Check |
|### 17. RMP2 `i <= j` pair symmetry and UMP2 OpenMP / shared-bra transform

- **Issue:** In `src/post_hf/mp2_rmp2.cpp:61–87`, `canonical_kernel` looped over all `n_occ^2` pairs instead of exploiting `(ia|jb) = (jb|ia)` pair symmetry (`i <= j`). In `src/post_hf/mp2_ump2.cpp:17–87`, `canonical_kernel` ran serially over 4-nested scalar loops for all three spin channels (`aa`, `ab`, `bb`); `ov_block_cross_to_ovov` (`src/post_hf/mp2_internal.cpp:47–68`) used a 4-nested scalar copy; and `make_eris_ump2` (`src/post_hf/mp2_internal.cpp:331–336`) ran `transform_eri` three separate times even though `ovov` and `ovOV` share the `(Ca_occ, Ca_virt)` bra legs.
- **Optimization tried:** Converted RMP2 `canonical_kernel` to iterate over the upper triangle `0 <= i <= j < n_occ` (doubling off-diagonal energy terms and mirroring `T2(j,i,b,a)`). Extracted a shared OpenMP `ump2_same_spin_channel` helper with `i <= j` symmetry for `aa`/`bb`, parallelized the `ab` channel with `collapse(2)` and row-pointer hoisting, replaced `ov_block_cross_to_ovov` with `Eigen::Map<RowMajor>`, and added `transform_eri_shared_bra` (`src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`) so `make_eris_ump2` computes `ovov` and `ovOV` in a single Quarter-1/Quarter-2 pass.
- **Blast radius:** `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2_ump2.cpp`, `src/post_hf/mp2_internal.cpp`, `src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`; affects conventional and RI RMP2/UMP2/ROMP2. Low risk.
- **Lessons learned:** `planck-dh-pt2-amplitude-density` (`0.42 s`), `planck-transform-eri` (`0.03 s`), `planck-transform-eri-sph` (`0.30 s`), `planck-ri-transform-equivalence` (`0.12 s`), and `planck-regression-smoke` (`14.87 s`, down from `15.51 s`) all passed. Against PySCF (`OMP_NUM_THREADS=4`, spherical, conventional SCF), `UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.25 s** (`dE = 1.29e-7 Eh`) and `RI-UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.19 s** (`dE = 1.28e-7 Eh`).

---|### 17. RMP2 `i <= j` pair symmetry and UMP2 OpenMP / shared-bra transform

- **Issue:** In `src/post_hf/mp2_rmp2.cpp:61–87`, `canonical_kernel` looped over all `n_occ^2` pairs instead of exploiting `(ia|jb) = (jb|ia)` pair symmetry (`i <= j`). In `src/post_hf/mp2_ump2.cpp:17–87`, `canonical_kernel` ran serially over 4-nested scalar loops for all three spin channels (`aa`, `ab`, `bb`); `ov_block_cross_to_ovov` (`src/post_hf/mp2_internal.cpp:47–68`) used a 4-nested scalar copy; and `make_eris_ump2` (`src/post_hf/mp2_internal.cpp:331–336`) ran `transform_eri` three separate times even though `ovov` and `ovOV` share the `(Ca_occ, Ca_virt)` bra legs.
- **Optimization tried:** Converted RMP2 `canonical_kernel` to iterate over the upper triangle `0 <= i <= j < n_occ` (doubling off-diagonal energy terms and mirroring `T2(j,i,b,a)`). Extracted a shared OpenMP `ump2_same_spin_channel` helper with `i <= j` symmetry for `aa`/`bb`, parallelized the `ab` channel with `collapse(2)` and row-pointer hoisting, replaced `ov_block_cross_to_ovov` with `Eigen::Map<RowMajor>`, and added `transform_eri_shared_bra` (`src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`) so `make_eris_ump2` computes `ovov` and `ovOV` in a single Quarter-1/Quarter-2 pass.
- **Blast radius:** `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2_ump2.cpp`, `src/post_hf/mp2_internal.cpp`, `src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`; affects conventional and RI RMP2/UMP2/ROMP2. Low risk.
- **Lessons learned:** `planck-dh-pt2-amplitude-density` (`0.42 s`), `planck-transform-eri` (`0.03 s`), `planck-transform-eri-sph` (`0.30 s`), `planck-ri-transform-equivalence` (`0.12 s`), and `planck-regression-smoke` (`14.87 s`, down from `15.51 s`) all passed. Against PySCF (`OMP_NUM_THREADS=4`, spherical, conventional SCF), `UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.25 s** (`dE = 1.29e-7 Eh`) and `RI-UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.19 s** (`dE = 1.28e-7 Eh`).

---|### 17. RMP2 `i <= j` pair symmetry and UMP2 OpenMP / shared-bra transform

- **Issue:** In `src/post_hf/mp2_rmp2.cpp:61–87`, `canonical_kernel` looped over all `n_occ^2` pairs instead of exploiting `(ia|jb) = (jb|ia)` pair symmetry (`i <= j`). In `src/post_hf/mp2_ump2.cpp:17–87`, `canonical_kernel` ran serially over 4-nested scalar loops for all three spin channels (`aa`, `ab`, `bb`); `ov_block_cross_to_ovov` (`src/post_hf/mp2_internal.cpp:47–68`) used a 4-nested scalar copy; and `make_eris_ump2` (`src/post_hf/mp2_internal.cpp:331–336`) ran `transform_eri` three separate times even though `ovov` and `ovOV` share the `(Ca_occ, Ca_virt)` bra legs.
- **Optimization tried:** Converted RMP2 `canonical_kernel` to iterate over the upper triangle `0 <= i <= j < n_occ` (doubling off-diagonal energy terms and mirroring `T2(j,i,b,a)`). Extracted a shared OpenMP `ump2_same_spin_channel` helper with `i <= j` symmetry for `aa`/`bb`, parallelized the `ab` channel with `collapse(2)` and row-pointer hoisting, replaced `ov_block_cross_to_ovov` with `Eigen::Map<RowMajor>`, and added `transform_eri_shared_bra` (`src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`) so `make_eris_ump2` computes `ovov` and `ovOV` in a single Quarter-1/Quarter-2 pass.
- **Blast radius:** `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2_ump2.cpp`, `src/post_hf/mp2_internal.cpp`, `src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`; affects conventional and RI RMP2/UMP2/ROMP2. Low risk.
- **Lessons learned:** `planck-dh-pt2-amplitude-density` (`0.42 s`), `planck-transform-eri` (`0.03 s`), `planck-transform-eri-sph` (`0.30 s`), `planck-ri-transform-equivalence` (`0.12 s`), and `planck-regression-smoke` (`14.87 s`, down from `15.51 s`) all passed. Against PySCF (`OMP_NUM_THREADS=4`, spherical, conventional SCF), `UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.25 s** (`dE = 1.29e-7 Eh`) and `RI-UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.19 s** (`dE = 1.28e-7 Eh`).

---|### 17. RMP2 `i <= j` pair symmetry and UMP2 OpenMP / shared-bra transform

- **Issue:** In `src/post_hf/mp2_rmp2.cpp:61–87`, `canonical_kernel` looped over all `n_occ^2` pairs instead of exploiting `(ia|jb) = (jb|ia)` pair symmetry (`i <= j`). In `src/post_hf/mp2_ump2.cpp:17–87`, `canonical_kernel` ran serially over 4-nested scalar loops for all three spin channels (`aa`, `ab`, `bb`); `ov_block_cross_to_ovov` (`src/post_hf/mp2_internal.cpp:47–68`) used a 4-nested scalar copy; and `make_eris_ump2` (`src/post_hf/mp2_internal.cpp:331–336`) ran `transform_eri` three separate times even though `ovov` and `ovOV` share the `(Ca_occ, Ca_virt)` bra legs.
- **Optimization tried:** Converted RMP2 `canonical_kernel` to iterate over the upper triangle `0 <= i <= j < n_occ` (doubling off-diagonal energy terms and mirroring `T2(j,i,b,a)`). Extracted a shared OpenMP `ump2_same_spin_channel` helper with `i <= j` symmetry for `aa`/`bb`, parallelized the `ab` channel with `collapse(2)` and row-pointer hoisting, replaced `ov_block_cross_to_ovov` with `Eigen::Map<RowMajor>`, and added `transform_eri_shared_bra` (`src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`) so `make_eris_ump2` computes `ovov` and `ovOV` in a single Quarter-1/Quarter-2 pass.
- **Blast radius:** `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2_ump2.cpp`, `src/post_hf/mp2_internal.cpp`, `src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`; affects conventional and RI RMP2/UMP2/ROMP2. Low risk.
- **Lessons learned:** `planck-dh-pt2-amplitude-density` (`0.42 s`), `planck-transform-eri` (`0.03 s`), `planck-transform-eri-sph` (`0.30 s`), `planck-ri-transform-equivalence` (`0.12 s`), and `planck-regression-smoke` (`14.87 s`, down from `15.51 s`) all passed. Against PySCF (`OMP_NUM_THREADS=4`, spherical, conventional SCF), `UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.25 s** (`dE = 1.29e-7 Eh`) and `RI-UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.19 s** (`dE = 1.28e-7 Eh`).

---|### 17. RMP2 `i <= j` pair symmetry and UMP2 OpenMP / shared-bra transform

- **Issue:** In `src/post_hf/mp2_rmp2.cpp:61–87`, `canonical_kernel` looped over all `n_occ^2` pairs instead of exploiting `(ia|jb) = (jb|ia)` pair symmetry (`i <= j`). In `src/post_hf/mp2_ump2.cpp:17–87`, `canonical_kernel` ran serially over 4-nested scalar loops for all three spin channels (`aa`, `ab`, `bb`); `ov_block_cross_to_ovov` (`src/post_hf/mp2_internal.cpp:47–68`) used a 4-nested scalar copy; and `make_eris_ump2` (`src/post_hf/mp2_internal.cpp:331–336`) ran `transform_eri` three separate times even though `ovov` and `ovOV` share the `(Ca_occ, Ca_virt)` bra legs.
- **Optimization tried:** Converted RMP2 `canonical_kernel` to iterate over the upper triangle `0 <= i <= j < n_occ` (doubling off-diagonal energy terms and mirroring `T2(j,i,b,a)`). Extracted a shared OpenMP `ump2_same_spin_channel` helper with `i <= j` symmetry for `aa`/`bb`, parallelized the `ab` channel with `collapse(2)` and row-pointer hoisting, replaced `ov_block_cross_to_ovov` with `Eigen::Map<RowMajor>`, and added `transform_eri_shared_bra` (`src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`) so `make_eris_ump2` computes `ovov` and `ovOV` in a single Quarter-1/Quarter-2 pass.
- **Blast radius:** `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2_ump2.cpp`, `src/post_hf/mp2_internal.cpp`, `src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`; affects conventional and RI RMP2/UMP2/ROMP2. Low risk.
- **Lessons learned:** `planck-dh-pt2-amplitude-density` (`0.42 s`), `planck-transform-eri` (`0.03 s`), `planck-transform-eri-sph` (`0.30 s`), `planck-ri-transform-equivalence` (`0.12 s`), and `planck-regression-smoke` (`14.87 s`, down from `15.51 s`) all passed. Against PySCF (`OMP_NUM_THREADS=4`, spherical, conventional SCF), `UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.25 s** (`dE = 1.29e-7 Eh`) and `RI-UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.19 s** (`dE = 1.28e-7 Eh`).

---|### 17. RMP2 `i <= j` pair symmetry and UMP2 OpenMP / shared-bra transform

- **Issue:** In `src/post_hf/mp2_rmp2.cpp:61–87`, `canonical_kernel` looped over all `n_occ^2` pairs instead of exploiting `(ia|jb) = (jb|ia)` pair symmetry (`i <= j`). In `src/post_hf/mp2_ump2.cpp:17–87`, `canonical_kernel` ran serially over 4-nested scalar loops for all three spin channels (`aa`, `ab`, `bb`); `ov_block_cross_to_ovov` (`src/post_hf/mp2_internal.cpp:47–68`) used a 4-nested scalar copy; and `make_eris_ump2` (`src/post_hf/mp2_internal.cpp:331–336`) ran `transform_eri` three separate times even though `ovov` and `ovOV` share the `(Ca_occ, Ca_virt)` bra legs.
- **Optimization tried:** Converted RMP2 `canonical_kernel` to iterate over the upper triangle `0 <= i <= j < n_occ` (doubling off-diagonal energy terms and mirroring `T2(j,i,b,a)`). Extracted a shared OpenMP `ump2_same_spin_channel` helper with `i <= j` symmetry for `aa`/`bb`, parallelized the `ab` channel with `collapse(2)` and row-pointer hoisting, replaced `ov_block_cross_to_ovov` with `Eigen::Map<RowMajor>`, and added `transform_eri_shared_bra` (`src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`) so `make_eris_ump2` computes `ovov` and `ovOV` in a single Quarter-1/Quarter-2 pass.
- **Blast radius:** `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2_ump2.cpp`, `src/post_hf/mp2_internal.cpp`, `src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`; affects conventional and RI RMP2/UMP2/ROMP2. Low risk.
- **Lessons learned:** `planck-dh-pt2-amplitude-density` (`0.42 s`), `planck-transform-eri` (`0.03 s`), `planck-transform-eri-sph` (`0.30 s`), `planck-ri-transform-equivalence` (`0.12 s`), and `planck-regression-smoke` (`14.87 s`, down from `15.51 s`) all passed. Against PySCF (`OMP_NUM_THREADS=4`, spherical, conventional SCF), `UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.25 s** (`dE = 1.29e-7 Eh`) and `RI-UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.19 s** (`dE = 1.28e-7 Eh`).

---|
| Post-HF / MP2 | `rmp2_make_rdm2(..., ao_repr=true)` (`nao=14`) | 1603.63 ms | 0.195 ms | **8,224x** | `chk=472.569` (exact) |
| Post-HF / MP2 | `rmp2_gamma1_intermediates` (`nocc=12, nvirt=36`) | 3.332 ms | 0.212 ms | **15.7x** | `chk=358.313` (exact) |
| Post-HF / RI | `build_ri_mo_block` (`nb=48, nfit=120, 12x36`) | 29.689 ms | 0.151 ms | **196.6x** | `chk=35.6888` (exact) |
| Post-HF / RCCSD | `H2O / cc-pvdz` RCCSD (`0.95s -> 0.026s/iter`) | 13.349 s | 0.418 s | **31.9x** | `E=-76.2400830689` Ha |
| Post-HF / RCCSDT | `planck-cc-residual-validation` | 47.27 s | 19.89 s | **2.38x** | 100% passed |
| Post-HF / Transforms | `transform_eri` (`nb=36, 10x26x10x26`) | 4.248 ms | 2.287 ms | **1.86x** | `chk=100.061` (exact) |
| DFT / Response | Ethanol RKS PBE/6-31G* SOSCF (`grid coarse`) | 8.320 s | 2.569 s | **3.24x** | Identical SOSCF trace |
| DFT / Gradient | `becke_partition_owner_derivatives` (`natoms=12, npts=2000`) | 4.262 ms | 3.456 ms | **1.23x** | `chk=-3.68598` (exact) |
| DFT / Gradient | Ethanol RKS PBE/6-31G* Analytic Gradient (`grid fine`) | 1.873 s | 1.628 s | **1.15x** | Identical gradient |
| Integrals / OS Fock | `ObaraSaika::_compute_fock_rhf` (`nb=48`) | 2.001 ms | 0.776 ms | **2.58x** | `chk=2.20615` (exact) |
| Integrals / OS Fock | `ObaraSaika::_compute_fock_uhf` (`nb=48`) | 1.685 ms | 0.965 ms | **1.75x** | `chk=-86.5538` (exact) |
| Integrals + SCF | Ethanol RHF/6-31G* Conventional OS / HGP | 0.446 s / 0.413 s | 0.327 s / 0.302 s | **1.36x / 1.37x** | `E=-154.0705214742` Ha |
| Suite (Mixed) | `planck-regression-smoke` | 26.70 s | 16.58 s | **1.61x** | 100% passed |
| Direct ERI / Fock | `12xH2O / 6-31G*` direct RHF (`0.209s -> 0.186s/iter`) | 3.24 s | 2.86 s | **1.13x** | `E=-912.0543427568` Ha |
| Integrals / Setup | `8xH2O / cc-pvdz` `build_shellpairs` deduplication | 5.99 s | 5.06 s | **1.18x** | `E=-608.1836401540` Ha (`RSS: 65.2M -> 58.7M`) |
| Post-HF / MP2 | `4xH2O / cc-pvdz` RMP2 (`transform_eri` Q1 slab + OpenMP) | 2.12 s | 1.64 s | **1.29x** | `E=-304.9146171117` Ha |
| Post-HF / UMP2 + RMP2 | `planck-regression-smoke` (RMP2 `i<=j` + UMP2 OpenMP/shared-bra) | 15.51 s | 14.87 s | **1.04x** | `UMP2 2xH2O+ dE=1.29e-7` vs PySCF |

### 17. RMP2 `i <= j` pair symmetry and UMP2 OpenMP / shared-bra transform

- **Issue:** In `src/post_hf/mp2_rmp2.cpp:61–87`, `canonical_kernel` looped over all `n_occ^2` pairs instead of exploiting `(ia|jb) = (jb|ia)` pair symmetry (`i <= j`). In `src/post_hf/mp2_ump2.cpp:17–87`, `canonical_kernel` ran serially over 4-nested scalar loops for all three spin channels (`aa`, `ab`, `bb`); `ov_block_cross_to_ovov` (`src/post_hf/mp2_internal.cpp:47–68`) used a 4-nested scalar copy; and `make_eris_ump2` (`src/post_hf/mp2_internal.cpp:331–336`) ran `transform_eri` three separate times even though `ovov` and `ovOV` share the `(Ca_occ, Ca_virt)` bra legs.
- **Optimization tried:** Converted RMP2 `canonical_kernel` to iterate over the upper triangle `0 <= i <= j < n_occ` (doubling off-diagonal energy terms and mirroring `T2(j,i,b,a)`). Extracted a shared OpenMP `ump2_same_spin_channel` helper with `i <= j` symmetry for `aa`/`bb`, parallelized the `ab` channel with `collapse(2)` and row-pointer hoisting, replaced `ov_block_cross_to_ovov` with `Eigen::Map<RowMajor>`, and added `transform_eri_shared_bra` (`src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`) so `make_eris_ump2` computes `ovov` and `ovOV` in a single Quarter-1/Quarter-2 pass.
- **Blast radius:** `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2_ump2.cpp`, `src/post_hf/mp2_internal.cpp`, `src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`; affects conventional and RI RMP2/UMP2/ROMP2. Low risk.
- **Lessons learned:** `planck-dh-pt2-amplitude-density` (`0.42 s`), `planck-transform-eri` (`0.03 s`), `planck-transform-eri-sph` (`0.30 s`), `planck-ri-transform-equivalence` (`0.12 s`), and `planck-regression-smoke` (`14.87 s`, down from `15.51 s`) all passed. Against PySCF (`OMP_NUM_THREADS=4`, spherical, conventional SCF), `UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.25 s** (`dE = 1.29e-7 Eh`) and `RI-UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.19 s** (`dE = 1.28e-7 Eh`).

---

## What was found

### 1. $O(N^8)$ 2-RDM AO transform and 5-nested 1-RDM loops in RMP2

- **Issue:** In `src/post_hf/mp2_rmp2.cpp`, `rmp2_make_rdm2(result, ao_repr=true)` (lines 260–277) transformed `dm2[p,q,r,s]` to the AO basis via an 8-nested scalar loop ($O(N_{\text{ao}}^4 N_{\text{mo}}^4)$), taking **1.60 s** at `nao=14`. In the same file, `rmp2_gamma1_intermediates` (lines 157–176) used 5-nested scalar loops for `dvv` and `doo`.
- **Optimization tried:** Factored `rmp2_make_rdm2(..., ao_repr=true)` into four sequential `Eigen::Map<RowMajor>` quarter-transformations (`O(N^5)` BLAS3 `dgemm`). In `rmp2_gamma1_intermediates`, precomputed `theta(i,j,c,b) = 2*t(i,j,c,b) - t(i,j,b,c)` once and contracted `dvv = T^T * theta` and `doo += T_i * theta_i^T` via BLAS3 `dgemm`.
- **Blast radius:** `src/post_hf/mp2_rmp2.cpp`; affects `rmp2_make_rdm2(..., ao_repr=true)`, `rmp2_gamma1_intermediates`, `rmp2_make_rdm1`, and MP2 gradients. Very low risk.
- **Lessons learned:** Factoring the 4-index transform into BLAS3 quarter-transforms yielded an **8,224x** speedup at `nao=14` (`1603.63 ms -> 0.195 ms`, `chk=472.569`), and precomputing `theta` sped up `rmp2_gamma1_intermediates` by **15.7x** (`3.332 ms -> 0.212 ms`, `chk=358.313`).

### 2. Scalar 4-nested loops and repeated OpenMP barriers in `transform_eri`

- **Issue:** In `src/post_hf/integrals.cpp` (`transform_eri`, lines 113–183), Quarters 2, 3, and 4 inside the `i` loop ran as 4-nested scalar loops wrapped in separate `#pragma omp parallel for collapse(2)` regions, with Quarter 4 accumulating in the innermost `sig` loop.
- **Optimization tried:** Replaced Quarters 2, 3, and 4 with `Eigen::Map<RowMajor>` BLAS3 `dgemm`s (`C2^T * T1`, `C3^T * T2_a`, `T3 * C4`) and added a zero-dimension early return. Kept Quarter 1's unit-stride OpenMP loop to preserve memory footprint.
- **Blast radius:** `src/post_hf/integrals.cpp`; affects all conventional post-HF modules (MP2, CC, CASSCF, TDDFT exchange, SCF stability). Low risk.
- **Lessons learned:** Removing 3 fork-join barriers per `i` and routing Quarters 2–4 to Accelerate `dgemm` improved `transform_eri` (`nb=36, 10x26x10x26`) from **4.248 ms** to **2.287 ms** (**1.86x**, `chk=100.061`).

### 3. Conventional Fock false sharing and inner-loop `ShellPair` construction

- **Issue:**
  1. `ObaraSaika::_compute_fock_rhf` and `_compute_fock_uhf` (`src/integrals/os.cpp:3427–3480`) accumulated directly into column-major `G(mu, nu)` inside the inner `sig` loop while parallelizing `mu` (false sharing + $O(N^4)$ stores) and read `density(lam, sig)` at stride `nb`.
  2. `build_eri_tensor_shellwise` (`os.cpp:3337, 3374`) and `RysQuad::_compute_2e_auto` (`rys.cpp:1462–1463`) constructed `ShellPair`s inside the component loops even though `shell_pairs` already held them.
  3. `HeadGordonPople::_compute_2e` (`hgp.cpp:1119–1141, 1411–1414`) built `HoistedQuartet` (and its `ShellPair`s) before Schwarz screening, and `os.cpp`/`rys.cpp`/`hgp.cpp` lacked shell-block `qmax` screening.
- **Optimization tried:** Transposed `density` once (`D_T(sig, lam)`), accumulated into register scalars with `#pragma omp simd reduction(...)`, and wrote `G(mu, nu)` once outside `lam, sig`. Precomputed an `O(1)` `pair_of[i*nb + j]` table and `qmax` block-level Schwarz bounds in `os.cpp` and `rys.cpp`. Deferred `HoistedQuartet`'s `nf*/sp*` construction into `prepare()` (`std::optional<ShellPair>`) behind `qmax` screening in `hgp.cpp`.
- **Blast radius:** `src/integrals/os.cpp`, `src/integrals/rys.cpp`, `src/integrals/hgp.cpp`; affects conventional SCF and conventional ERI tensor builds. Low risk.
- **Lessons learned:** `Q` is an `Eigen::MatrixXd` in `os.cpp` (`Q(i, j)`) but a flat `std::vector<double>` in `rys.cpp` and `hgp.cpp` (`Q[i * nb + j]`). Fixing Fock layout + `ShellPair` reuse gave **2.58x** on `_compute_fock_rhf` (`2.001 ms -> 0.776 ms`), **1.75x** on `_compute_fock_uhf` (`1.685 ms -> 0.965 ms`), and **1.36x / 1.37x** end-to-end on ethanol RHF/6-31G* conventional OS/HGP SCF.

### 4. Redundant $O(N^3)$ GEMMs in SCF DIIS and unconditional `V_pcm` allocation

- **Issue:** In `src/scf/scf.cpp` (`run_rhf:787`, `run_uhf:1391–1392`, `run_rohf:2166`), the Pulay error `X^T (F*P*S - S*P*F) X` performed 4 `O(nb^3)` matrix products per spin channel per SCF iteration, and `run_rhf` allocated/zeroed `V_pcm` and `F_gas` even when PCM was disabled.
- **Optimization tried:** Used symmetry `X^T(S P F)X = (X^T(F P S)X)^T` to compute `e_half = X^T * (F * P * S) * X; e = e_half - e_half.transpose()`, halving the `O(nb^3)` products, and skipped `V_pcm`/`F_gas` allocation when PCM is off.
- **Blast radius:** `src/scf/scf.cpp`; affects all DIIS RHF/UHF/ROHF loops. Very low risk.
- **Lessons learned:** Exploiting exact matrix symmetry removes half of the $O(N^3)$ DIIS error work per SCF cycle with zero numerical drift.

### 5. Per-iteration XC kernel recomputation in RKS/UDH response solvers

- **Issue:** `build_ks_orbital_hessian_op` (`src/dft/ks_orbital_hessian.cpp:104–117`) and `make_udh_ks_response_operator` (`src/dft/udh_ks_response.cpp:165–174`) called `compute_analytic_xc_hessian_vector_product[_polarized]` inside the iterative solver lambda, re-evaluating the ground-state density and LibXC `vxc`/`fxc` on every GMRES iteration.
- **Optimization tried:** Precomputed `prepare_rks_xc_kernel` (or `prepare_uks_xc_kernel` for meta-GGA RKS and UDH) once before returning the operator lambda, and called `kernel->apply(...)` inside the lambda.
- **Blast radius:** `src/dft/ks_orbital_hessian.cpp`, `src/dft/udh_ks_response.cpp`; affects RKS SOSCF, CPHF/CPKS, DH Z-vector, and UDH response solvers. Low risk.
- **Lessons learned:** On ethanol PBE/6-31G* SOSCF (`grid coarse`, 66 orbital Hessian-vector products), caching the XC kernel reduced end-to-end wall time from **8.320 s** to **2.569 s** (**3.24x** speedup) with identical SOSCF convergence history (on `grid fine`, the uncached baseline stalled for >7.5 minutes).

### 6. Per-point allocations and $O(N_{\text{atoms}}^2)$ pair recomputation in Becke derivatives and `ks_matrix.cpp`

- **Issue:** `becke_partition_owner_derivatives` (`src/dft/dft_gradient.cpp:213–359`) allocated `downer`/`dsum` per grid point and recomputed `di`/`ui` and interatomic `Rij`/`eij`/`aij` for all $N_{\text{atoms}}(N_{\text{atoms}}-1)/2$ pairs at every point. `ks_matrix.cpp:accumulate_block` (`lines 81–133`) allocated `a0`/`ck`/`t` per 128-point block and omitted `noalias()`.
- **Optimization tried:** Hoisted `downer`, `dsum`, `di`, `ui`, and a coordinate-validated `thread_local` pair table into `Scratch` in `dft_gradient.cpp`, and hoisted `a0`/`ck`/`t` into `thread_local` scratch in `ks_matrix.cpp` with `A.noalias() = ...`.
- **Blast radius:** `src/dft/dft_gradient.cpp`, `src/dft/ks_matrix.cpp`; affects DFT/DH nuclear gradients and KS matrix builds. Low risk.
- **Lessons learned:** Keying a `thread_local` geometry cache on coordinate values (not pointer addresses) keeps geometry optimization steps safe. Speedup was **1.23x** on `becke_partition_owner_derivatives` (`4.262 ms -> 3.456 ms`) and **1.15x** end-to-end on ethanol PBE/6-31G* analytic gradient (`1.873 s -> 1.628 s`).

### 7. 5-nested scalar loop and per-pair allocations in `build_ri_mo_block`

- **Issue:** `HartreeFock::Correlation::RI::build_ri_mo_block` (`src/post_hf/ri/ri_eri.cpp:2901–2947`) ran a serial 5-nested loop over `(mu, nu, i, a, Q)`, heap-allocating 5 `Eigen::RowVectorXd` temporaries per `(mu, nu)` pair.
- **Optimization tried:** Precomputed MPI-owned `(mu, nu, pair_row)` pairs once, parallelized over `Q`, unpacked `pair_factors.col(Q)` into a symmetric `B_Q(nb, nb)`, and ran two BLAS3 `dgemm`s (`C_row^T * B_Q * C_col`) directly into `b_pq.col(Q)`.
- **Blast radius:** `src/post_hf/ri/ri_eri.cpp`; affects RI-MP2, RI-CC, and RI-CASSCF. Low risk.
- **Lessons learned:** Trading an $O(N_{\text{ao}}^2)$ unpack per `Q` for two contiguous BLAS3 `dgemm`s and `Q`-level OpenMP gave a **196.6x** speedup (`29.689 ms -> 0.151 ms`, `chk=35.6888`).

### 8. 6-nested scalar loops in RCCSD `build_intermediates` and `build_residuals`

- **Issue:** `src/post_hf/cc/ccsd.cpp:258–444` evaluated all $O(N_o^2 N_v^4)$, $O(N_o^3 N_v^3)$, and $O(N_o^4 N_v^2)$ contractions as serial 5- and 6-nested scalar loops, taking **0.950 s/iter** (**13.35 s** total) on `H2O / cc-pvdz` vs **0.04 s** in PySCF.
- **Optimization tried:** Replaced all major contractions with `Eigen::Map<RowMajor>` BLAS3 `dgemm`s (zero-copy in-place for `oovv*tau`, `tau^T*oovv`, `wmnij^T*tau`, `tau*wabef^T`, `t2*fae2^T`, `fmi2^T*t2`, `ovvv*t1^T`, plus compact permutation buffers for `t2*wmbej` and `t1*t1*ovov`).
- **Blast radius:** `src/post_hf/cc/ccsd.cpp`; affects all spin-orbital RCCSD runs. Low risk.
- **Lessons learned:** `H2O / cc-pvdz` RCCSD dropped from **0.950 s/iter** to **0.026 s/iter** (**36.5x/iter**, **31.9x** end-to-end: `13.349 s -> 0.418 s`), matching PySCF to `4.95e-10 Eh`.

### 9. Scalar 5- and 8-nested loops in `tensor_backend.cpp`

- **Issue:** In `src/post_hf/cc/tensor_backend.cpp`, `build_dressed_spin_orbital_system` (`lines 790–838`) used four serial 5-nested scalar loops, and `build_dressed_triples_residual` (`lines 1794–1897`) used a serial 8-nested scalar loop for all triples residual contractions.
- **Optimization tried:** Converted all 4 dressing stages to `Eigen::Map<RowMajor>` BLAS3 `dgemm`s, evaluated `w_oooo * t3` via a single BLAS3 `dgemm`, parallelized `(i, j, k)` with OpenMP, and evaluated all three `w_vvvv * t3` terms per `(i, j, k)` via BLAS3 `dgemm`.
- **Blast radius:** `src/post_hf/cc/tensor_backend.cpp`; affects `TensorProduction` RCCSDT. Low risk.
- **Lessons learned:** `planck-cc-residual-validation` dropped from **47.27 s** to **19.89 s** (**2.38x** speedup) with all residual checks passing.

### 10. $O(N_{\text{pts}} N_{\text{ao}}^2)$ scalar loops in DH-PT2 XC-II gradients

- **Issue:** `src/dft/dh_pt2_gradient.cpp` (`build_dh_eq33_xc_fixed_density_gradient`, `lda_difference_ao_gradient`, `gga_difference_ao_gradient`) called `drho_channel` and `dg_axis_spin` inside serial `p` loops, incurring $O(N_{\text{pts}} N_{\text{ao}}^2)$ strided scalar work.
- **Optimization tried:** Precomputed `P_phi = ao.values * P_sym` (and `P_gx/y/z` for GGA) once via BLAS3 `dgemm` and parallelized the `p` loops with deterministic per-thread `local_grads` accumulation.
- **Blast radius:** `src/dft/dh_pt2_gradient.cpp`; affects double-hybrid analytic nuclear gradients. Low risk.
- **Lessons learned:** Factoring `P_sym` out of the grid loop removes an entire $N_{\text{ao}}$ factor from the inner loop and enables deterministic OpenMP parallelization (all 6 `planck-dh-*` / `planck-udh-xc-ii-*` tests pass).

### 11. Two-pass AO grid evaluation and single-trial TDDFT kernel calls

- **Issue:** `evaluate_screened_ao_basis_on_grid` (`src/dft/ao_grid.h:482–548`) evaluated all AOs in Pass 1, discarded the values, and re-evaluated kept AOs in Pass 2 while copying `points` in both passes. `src/dft/tddft.cpp:509–540` called `UKSXCKernel::apply` one `(j, b)` pair at a time instead of `apply_batch`.
- **Optimization tried:** Retained kept `(v, gx, gy, gz)` columns during Pass 1 in per-block buffers, changed `grid_points` to `Eigen::Ref<const Eigen::MatrixXd>`, and batched up to 64 transition densities per `UKSXCKernel::apply_batch` call in `tddft.cpp`.
- **Blast radius:** `src/dft/ao_grid.h`, `src/dft/tddft.cpp`; affects screened DFT grids and UKS TDDFT XC assembly. Low risk.
- **Lessons learned:** Eliminating Pass 2 halves AO evaluation and `exp()` calls with zero change to `ScreenedAOGrid`.

### 12. Per-ket allocations and redundant `slater_condon_element` in CI sigma build

- **Issue:** `apply_ci_hamiltonian` (`src/post_hf/ci/ci.cpp:554–690`) allocated two `std::vector<int>`s per ket via `occupied_orbitals`, and re-discovered excitation indices and parity inside `slater_condon_element` for every double excitation.
- **Optimization tried:** Replaced `occupied_orbitals` with stack `std::array<int, 64>` bit-scans, hoisted outer fermion operators out of inner loops, and computed `hij` directly from `phase * g_act(...)` via `accumulate_known`.
- **Blast radius:** `src/post_hf/ci/ci.cpp`; affects FCI/RASCI Davidson iterations and CASSCF CI solves. Low risk.
- **Lessons learned:** `FermionOpResult` stores `.phase` (not `.sign`), matching `slater_condon_element`'s `double_parity` convention directly when orbitals are ordered. Contributed to `planck-regression-smoke` dropping from **26.70 s** to **16.58 s** (**1.61x**).

### 13. Direct/block ERI micro-optimizations (`ShellPair`, `hgp_block::hrr`, `low_l_eri`, `fused_fock`)

- **Issue:** `ShellPair::ShellPair` (`src/base/types.h:1048`) used `std::pow(pi * inv_zeta, 1.5)`; `hgp_block::hrr` (`src/integrals/hgp_block_eri.h:280–300`) stored `K[c * Nd + d]` with stride-`Nd` inner loops; `low_l_shell_eri` (`src/integrals/low_l_eri.h:67–96`) recomputed `delta`, `rho`, and `PQ` in Pass 2; and `fused_fock.h` lacked `Q(i,j)*qmax[ket]` hoisting in `bra_body` (`line 660`) and used stride-`nb` `d`-writes in `dense_body` (`lines 935–946`).
- **Optimization tried:** Replaced `std::pow(x, 1.5)` with `x * std::sqrt(x)`, transposed `K` in `hgp_block::hrr` to `K[d * nfk + (c - f0)]` for unit-stride ket HRR, cached `(PQ, inv_delta, base)` from Pass 1 in `low_l_shell_eri`'s `boys_scratch`, hoisted `Q(i,j)*qmax[ket]` in `bra_body`, and converted `d`-writes in `dense_body` to unit-stride (exact under the trailing `0.5*(out + out^T)` symmetrization).
- **Blast radius:** `src/base/types.h`, `src/integrals/hgp_block_eri.h`, `src/integrals/low_l_eri.h`, `src/integrals/fused_fock.h`; affects all direct and conventional ERI paths. Low risk.
- **Lessons learned:** On `12xH2O / 6-31G*` direct RHF, wall time improved from **3.24 s** (`0.209 s/iter`) to **2.86 s** (`0.186 s/iter`, **1.13x**), while `cc-pvdz` (`0.053 s/iter`) and `cc-pvtz` (`0.365 s/iter`) remained within noise because their runtime is dominated by `HgpBlockKernel::vrr_lanes` (`VL` working-set size and `(e, f)` stride on `cc-pvtz`) and `Boys + closed forms` on `cc-pvdz`.

### 14. Packed `VL` & `(e, f)` pruning in `HgpBlockKernel::vrr_lanes` (reverted)

- **Issue:** In `src/integrals/hgp_block_eri.h:142–241, 344–373`, `VL` allocates `Ne * Nf * (M + 1) * B` doubles (`352 KB` for `(dd|dd)`, `2.94 MB` for `(ff|ff)`) and computes `(e, f)` pairs with `|e| + (LCD - |f|) < LA`.
- **Optimization tried:** Added `vrr_lanes_packed` using a per-block `v_off[f * Ne + e]` offset table to pack `M + 1 - |e| - |f|` Boys orders and skip `|e| < LA - (LCD - |f|)`.
- **Blast radius:** `src/integrals/hgp_block_eri.h` (reverted after benchmarking; `planck-hgp-triangular-contract`, `planck-eri-engine-validation`, `planck-eri-libcint-validation` passed).
- **Lessons learned:** On Apple Silicon (large L1/L2 caches), rebuilding `v_off` per shell block and performing indirect `v_off[f * Ne + e]` loads in the inner VRR loop slightly regressed `8xH2O / cc-pvdz` (`0.230 -> 0.252 s/iter`) and was within noise on `3xH2O / cc-pvtz` (`0.365 -> 0.358 s/iter`). Keeping the closed-form `(e * Nf + f) * Md * B` arithmetic indexing is faster; any future `VL` packing would need compile-time `(LA, LB, LC, LD)` template offsets rather than a runtime `v_off` table.

### 15. Shell-level `PrimitivePair` geometry deduplication in `build_shellpairs`

- **Issue:** `expand_shell_groups_to_ao_pairs` (`src/integrals/shellpair.cpp:41–82`) constructed an independent `ShellPair(cvA, cvB)` for every AO component pair `(ia, ib)` (`36` times for a `(d, d)` shell pair), recomputing `std::exp`, `std::sqrt`, `1/zeta`, `center`, `pA`, and `pB` identically on every component.
- **Optimization tried:** Added `ShellPair::build_shell_prototype` and `ShellPair::from_prototype` in `src/base/types.h` (`lines 1074–1155`) and updated `expand_shell_groups_to_ao_pairs` (`src/integrals/shellpair.cpp:48–103`) to build one shell-level prototype per `(ga, gb)` shell pair and instantiate all AO pairs from it (copying `primitive_pairs` directly when `max_norm <= 1.0`, or scaling `coeff_product` by `sA._component_norm * sB._component_norm` otherwise while preserving the exact `1e-24` cutoff).
- **Blast radius:** `src/base/types.h`, `src/integrals/shellpair.cpp`; affects all ERI/SCF/gradient/post-HF setup paths. Low risk.
- **Lessons learned:** On `8xH2O / cc-pvdz` (`nb=200`), wall time improved from **5.99 s** to **5.06 s** (**1.18x** end-to-end) and peak RSS dropped from **65.2 MB** to **58.7 MB**, with exact energy agreement against PySCF (`4.73e-11 Eh`) and all ERI/Libcint validation tests passing.

### 16. `transform_eri` Quarter-1 slab `dgemm`, OpenMP `canonical_kernel`, and `ov_block_to_ovov`

- **Issue:** In `src/post_hf/integrals.cpp:116–134`, `transform_eri` Quarter 1 still ran a scalar OpenMP loop over `(nu, lam, mu)` for each `i`, reading the entire `nb^4` ERI tensor `n1` times. In `src/post_hf/mp2_rmp2.cpp:61–78`, `canonical_kernel` ran serially over `(i, j, a, b)`. In `src/post_hf/mp2_internal.cpp:42–48`, `ov_block_to_ovov` copied `gram` via a 4-nested scalar loop.
- **Optimization tried:** Batched `transform_eri` Quarter 1 in `i`-slabs capped at 64 MB via `C1_slab^T * eri_mat` BLAS3 `dgemm`; parallelized `canonical_kernel` over `(i, j)` with `collapse(2) reduction(+:e_ss, e_os)` and hoisted `eija`/`gijab_row`; replaced `ov_block_to_ovov`'s 4-nested loop with `Eigen::Map<RowMajor>(ovov.data(), nov, nov) = gram`.
- **Blast radius:** `src/post_hf/integrals.cpp`, `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2_internal.cpp`; affects conventional MP2, RI-MP2, CC, and CASSCF integral transforms. Low risk.
- **Lessons learned:** On `4xH2O / cc-pvdz` RMP2 (`nb=96, nocc=20`), end-to-end wall time dropped from **2.12 s** to **1.64 s** (**1.29x**, `dE = 7.52e-10 Eh` vs PySCF) and `planck-regression-smoke` improved from **16.58 s** to **15.51 s**.

### 17. RMP2 `i <= j` pair symmetry and UMP2 OpenMP / shared-bra transform

- **Issue:** In `src/post_hf/mp2_rmp2.cpp:61–87`, `canonical_kernel` looped over all `n_occ^2` pairs instead of exploiting `(ia|jb) = (jb|ia)` pair symmetry (`i <= j`). In `src/post_hf/mp2_ump2.cpp:17–87`, `canonical_kernel` ran serially over 4-nested scalar loops for all three spin channels (`aa`, `ab`, `bb`); `ov_block_cross_to_ovov` (`src/post_hf/mp2_internal.cpp:47–68`) used a 4-nested scalar copy; and `make_eris_ump2` (`src/post_hf/mp2_internal.cpp:331–336`) ran `transform_eri` three separate times even though `ovov` and `ovOV` share the `(Ca_occ, Ca_virt)` bra legs.
- **Optimization tried:** Converted RMP2 `canonical_kernel` to iterate over the upper triangle `0 <= i <= j < n_occ` (doubling off-diagonal energy terms and mirroring `T2(j,i,b,a)`). Extracted a shared OpenMP `ump2_same_spin_channel` helper with `i <= j` symmetry for `aa`/`bb`, parallelized the `ab` channel with `collapse(2)` and row-pointer hoisting, replaced `ov_block_cross_to_ovov` with `Eigen::Map<RowMajor>`, and added `transform_eri_shared_bra` (`src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`) so `make_eris_ump2` computes `ovov` and `ovOV` in a single Quarter-1/Quarter-2 pass.
- **Blast radius:** `src/post_hf/mp2_rmp2.cpp`, `src/post_hf/mp2_ump2.cpp`, `src/post_hf/mp2_internal.cpp`, `src/post_hf/integrals.h`, `src/post_hf/integrals.cpp`; affects conventional and RI RMP2/UMP2/ROMP2. Low risk.
- **Lessons learned:** `planck-dh-pt2-amplitude-density` (`0.42 s`), `planck-transform-eri` (`0.03 s`), `planck-transform-eri-sph` (`0.30 s`), `planck-ri-transform-equivalence` (`0.12 s`), and `planck-regression-smoke` (`14.87 s`, down from `15.51 s`) all passed. Against PySCF (`OMP_NUM_THREADS=4`, spherical, conventional SCF), `UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.25 s** (`dE = 1.29e-7 Eh`) and `RI-UMP2 2xH2O+ / cc-pvdz` runs in **0.33 s** vs **0.19 s** (`dE = 1.28e-7 Eh`).

---

## Verification

- **Targeted tests (after final edits):** `planck-eri-engine-validation`, `planck-udh-ks-response`, `planck-dft-ks-response`, `planck-dft-xc-gradient-threads`, `planck-dft-analytic-hessian-production`, `planck-dft-grid-invariants`, `planck-cc-tensor-validation`, `planck-cc-residual-validation`, `planck-casscf-internal`, all 6 `planck-dh-*` / `planck-udh-xc-ii-*` tests, and `planck-regression-smoke` all passed.
- **Full CTest suite (after Investigations 1–7):** `103/104` CTest targets passed (`planck-regression-extended` had `395/423` cases pass; the `28` failures were `26` `*_mpi_*` cases blocked by sandbox `MPI_Init` and `2` pre-existing `rccsdt_sto3g` log-string mismatches).
- **PySCF head-to-head:** RHF direct SCF (`tests/benchmarks/pyscf_bench.py`, 4 threads) is **2.0x–5.5x faster per iteration** than PySCF direct SCF across `6-31g*`, `cc-pvdz`, and `cc-pvtz`; `CASSCF(4,4) / cc-pvtz` (C1) is **2.75x faster** end-to-end (**1.86 s** vs **5.11 s**).
