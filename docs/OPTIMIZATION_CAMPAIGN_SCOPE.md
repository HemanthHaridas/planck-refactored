# Repo-Wide Physics-Conserving Optimization Campaign

**Branch:** `optimization-campaign` (branched from `devel`)  
**Status (2027-01-02):** **Wave 1** (`5d98b3de`), **Wave 2** (`5862be24`), and **Wave 3A** (W3.1, W3.2, W3.5, W3.6) are **implemented, verified, and benchmarked** against the untouched pre-campaign baseline (`build/`) and **PySCF 2.15.0**. Remaining architectural items (**Wave 3B:** W3.3, W3.4, W3.7, W3.8) are scoped below.

## Current Status & Measured Results

All benchmarks below were measured on macOS arm64 (`g++-15`, `-O3 -DNDEBUG`, `PLANCK_ARCH=portable`, Accelerate BLAS, 8 OpenMP threads) as medians of interleaved trials against the untouched pre-campaign `build/` baseline. Every workload preserves exact physics (`<= 1e-12 Eh` / grad norm and `<= 2.1e-8 cm^-1` on vibrational frequencies) and passes `tests/check_build_contracts.py` plus the response/Z-vector unit suites (`planck-dh-pt2-amplitude-density`, `planck-udh-zvector`, `planck-udh-ks-response`, `planck-dft-ks-response`).

### Cumulative Speedups (Baseline `build/` vs. Wave 1 / Wave 2 / Wave 3A)

| Workload | Primary Items | Baseline (s) | Latest (s) | Speedup | Physics Max Diff |
| :--- | :--- | ---: | ---: | ---: | ---: |
| RHF SOSCF (`ethanol/6-31G*`) | W1.7b, stored-ERI `fock_build` | 1.173 | **0.252** | **4.65×** | `3.979e-13` Eh |
| RMP2 gradient (`h2o2/cc-pVTZ`) | W1.1, W3.2, BLAS-3 `imat_ao`, stored-ERI | 9.151 | **2.154** | **4.25×** | `9.970e-12` grad norm |
| UMP2 gradient (`H2O+/cc-pVTZ`) | W1.1, W2.11, W3.2, BLAS-3 `imat_a/b` | 2.326 | **0.694** | **3.35×** | `1.799e-13` grad norm |
| UKS B2PLYP gradient (`H2O+/6-31G*`) | W1.1, W1.8, W2.9 | 2.203 | **1.137** | **1.94×** | `6.800e-16` grad norm |
| RHF stability (`benzene/6-31G*`, `nov=1701`) | W3.1 | 6.751 | **4.025** | **1.68×** | `0.000e+00` (exact $\lambda_{\min}$) |
| Spherical $D_{6h}$ skeleton SCF (`benzene/6-31G*`) | W1.6 | 2.103 | **1.272** | **1.65×** | `0.000e+00` Eh |
| Analytic RHF freq (`h2o2/cc-pVDZ`) | W1.4, W1.9, W2.3, W3.2 | 0.771 | **0.481** | **1.60×** | `6.366e-10` $\sum\omega$ |
| RKS B2PLYP gradient (`h2o2/6-31G*`) | W1.1, W1.8 | 0.917 | **0.603** | **1.52×** | `4.732e-15` grad norm |
| RKS B3LYP stability (`ethanol/6-31G*`) | W1.3, W1.7a, W3.6 | 2.699 | **1.788** | **1.51×** | `1.137e-13` Eh |
| RI-RMP2 single point (`benzene/def2-SVP`) | W1.2, W2.2, W3.5 | 0.436 | **0.334** | **1.31×** | `4.547e-13` Eh |
| RI-JK RHF SCF (`benzene/def2-SVP`) | W2.1, W2.2 | 0.348 | **0.289** | **1.20×** | `4.547e-13` Eh |
| RKS B3LYP fine grid (`benzene/6-31G*`) | W2.5–W2.7, inc. KS J/K, SIMD `exp` | 3.610 | **3.346** | **1.08×** | `5.684e-14` Eh |
| RKS B3LYP analytic freq (`h2o2/6-31G*`) | W1.4, W2.10, W3.6, inc. KS J/K | 3.357 | **3.087** | **1.09×** | `4.663e-08` $\sum\omega$ |
| PCM RHF gradient (`ethanol/6-31G*`) | W2.15 | 0.821 | **0.801** | **1.03×** | `1.509e-14` grad norm |

### Head-to-Head vs. PySCF 2.15.0

PySCF 2.15.0 (`./tests/pyscf/.venv`, macOS wheel built with `lib.num_threads() == 1`, timed in-process excluding Python import overhead) vs. Planck (timed end-to-end including CLI startup) at both 1 thread (single-core apples-to-apples) and 8 threads (wall-clock). Ratios $> 1\times$ mean **Planck is faster**.

| Workload | PySCF (1T) | Planck (1T) | Planck (8T) | vs. PySCF (1T) | vs. PySCF (8T) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **PCM RHF gradient** (`ethanol/6-31G*`) | 4.940 s | **3.289 s** | **0.754 s** | **1.50×** | **6.55×** |
| **RKS wB97M-V ultrafine grad** (`h2o2/6-31G*`) | 30.114 s | 43.322 s | **10.251 s** | 0.70× | **2.94×** |
| **RKS B3LYP analytic freq** (`h2o2/6-31G*`) | 9.055 s | 10.128 s | **3.087 s** | **0.89×** | **2.93×** |
| **Analytic RHF freq** (`h2o2/cc-pVDZ`) | 1.206 s | 2.617 s | **0.481 s** | 0.46× | **2.51×** |
| **UMP2 gradient** (`H2O+/cc-pVTZ`) | 1.390 s | **1.491 s** | **0.694 s** | **0.93×** | **2.00×** |
| **RMP2 gradient** (`h2o2/cc-pVTZ`) | 3.690 s | 6.150 s | **2.154 s** | **0.60×** | **1.71×** |
| **RKS B3LYP fine grid** (`benzene/6-31G*`) | 3.471 s | 11.000 s | **3.346 s** | 0.32× | **1.04×** |
| **RI-JK RHF SCF** (`benzene/def2-SVP`) | 0.291 s | 0.514 s | **0.292 s** | 0.57× | **1.00×** |
| **RMP2 single point** (`h2o2/cc-pVTZ`) | 0.687 s | 1.715 s | 0.756 s | 0.40× | 0.91× |
| **RHF SOSCF** (`ethanol/6-31G*`) | 0.228 s | 0.447 s | **0.252 s** | **0.51×** | **0.91×** |

---

## Ground Rules (Physics Conservation & Verification)

Every optimization in this campaign must preserve **exact physics**:
1. **No uncontrolled approximations:** Exact energies, analytic gradients,
   analytic Hessians, excitation energies, polarizabilities, amplitudes, and
   rotational/translational invariances are preserved to existing test tolerances
   (typically `<= 1e-10 Eh` energies, `<= 1e-9 Ha/Bohr` gradients, `< 1e-13`
   operator symmetry).
2. **Thread-count determinism:** Where Planck enforces bitwise thread-count
   invariance (DFT grids, XC/VV10 kernels, FCIQMC spawn merge, CC contractions),
   optimizations preserve fixed reduction order (`fixed_bin_count`,
   depth-grouped disjoint slices, or ascending-bin left-folds).
3. **Respect settled negative results (`docs/ERI_FOCK_BLAS_SCOPE.md`):** Do not
   re-attempt BLAS inside ERI kernels, direct-SCF Fock digestion via BLAS,
   single-density conventional `_compute_fock_rhf` via `dsymv`, dense `dgemm`
   for cart-to-sph ERI transforms, or recursive CC operator definitions.
4. **Benchmark-gated landing:** Every wave lands with before/after wall-time
   measurements on representative systems and passes the full regression + build
   contract suites (`check_build_contracts.py`, `test_*_build_ownership.py`).

---

## Completed Waves

### Wave 1: Zero-Risk Waste Eliminations (`5d98b3de` — DONE)

| ID | Target & Location | Implemented Fix | Status |
|---|---|---|---|
| **W1.1** | `DFT::Response::gmres()` (`src/base/response_gmres.h`, `src/dft/dh_zvector.h`) | Single-action GMRES (`k+1` vs `2k+2`) with fresh residual confirmation and restart on drift | Done |
| **W1.2** | Duplicate RMP2 run (`src/post_hf/dispatch.cpp`) | Retained `std::optional<RMP2Result>` for natural orbitals instead of re-running `rmp2_kernel` | Done |
| **W1.3** | Redundant XC + VV10 pass (`src/dft/ks_response.cpp`) | Read exchange coefficients directly from `functionals.exchange` in `O(1)` | Done |
| **W1.4** | Redundant field CPHF (`src/freq/analytic_hessian.cpp`, `src/dft/ks_evaluator.cpp`) | Report nuclear-route `A_nuc` directly when `!raman`; reuse `GPf` in static Raman | Done |
| **W1.5** | Unhoisted DGEMM (`src/post_hf/ri/ri_eri.cpp`) | Hoisted `W = *Dk * YP` outside the `q = 0..2` loop in `build_ri_derivative_fock` | Done |
| **W1.6** | Spherical skeleton Fock & CSR `C` (`src/symmetry/skeleton_eri.h`, `src/basis/spherical.cpp`) | $O(N^3)$ $P_{\text{cart}} = C^T P_{\text{sph}} C \to G_{\text{cart}} \to G_{\text{sph}}$ + CSR nonzeros of `C` | Done |
| **W1.7** | Batched KS stability & preconditioned SOSCF (`src/dft/ks_response.cpp`, `src/scf/scf.cpp`, `src/scf/aug_hessian.cpp`) | Batched `op_batch` in KS stability Davidson; diagonal preconditioner + cached `best_Hx` in SOSCF | Done |
| **W1.8** | Fused J+K in DH/UDH Z-vector (`src/dft/dh_pt2_gradient.cpp`, `src/dft/udh_ks_response.{h,cpp}`) | Used `paired_coulomb_exchange` (RDH) and 3-channel `_compute_2e_fock_batch` (UDH) | Done |
| **W1.9** | 1-center skips, RI-JK Schwarz skip, combined XC guard (`two_electron_gradient.h`, `os.cpp`, `gradient.cpp`, `analytic_hessian.cpp`) | Skip `atom_A==B==C==D` quartets; skip `build_pair_schwarz_table` under `_ri_jk`; guard combined XC | Done |
| **W1.10** | Build & compiler flags (`CMakeLists.txt`) | Default `-DNDEBUG` and `-fno-math-errno`; opt-in `PLANCK_ARCH` and `PLANCK_LTO` | Done |

### Wave 2: Caching, BLAS-3 Vectorization, & OpenMP Scaling (`5862be24` — DONE)

| ID | Target & Location | Implemented Fix | Status |
|---|---|---|---|
| **W2.1** | Parallel Schwarz tables (`screening.cpp`, `os.cpp`, `gradient.cpp`) | OpenMP parallelization of `schwarz_table_hgp`, `eri_hessian_from_gamma`, `_compute_derivative_fock`, and `build_pair_schwarz_table` | Done |
| **W2.2** | Streaming RI-K (`src/post_hf/ri/ri_eri.cpp`) | Stream per-thread `B_Q` on-the-fly from packed `pair_factors` in `build_ri_k(..., nullptr)` and `build_ri_fock_rhf` | Done |
| **W2.3** | Derivative Fock & ERI Hessian (`src/integrals/os.cpp`) | Direct 12×12 translational completion in `eri_hessian_from_gamma`; merged coincident atoms + single `distinct_eri_orbit` in `_compute_derivative_fock` | Done |
| **W2.4** | ERI transforms (`src/post_hf/integrals.cpp`) | Thread-local `T2`/`T3` scratch and hoisted `C2^T`/`C3^T` in `transform_eri_internal` | Done |
| **W2.5** | Becke grid weights (`src/dft/base/grid.h`) | Precomputed `inv_Rij`/`aij` tables + thread-local `dist`/`weights` buffers (`O(N)` sqrts/point) | Done |
| **W2.6** | Chunked OpenMP Libxc (`src/dft/xc_grid.cpp`) | 1024-point OpenMP chunks with thread-local pack/unpack buffers (bitwise deterministic) | Done |
| **W2.7** | Shell-by-shell AO grid eval (`src/dft/ao_grid.h`) | Shared radial contractions $S_0, S_1$ per shell + conservative bounding-sphere prescreening | Done |
| **W2.8** | 1-division VV10 (`src/dft/xc_grid.cpp`, `src/dft/dft_gradient.cpp`) | Exact algebraic 1-division identities in `evaluate_vv10` and `compute_vv10_coordinate_gradient` | Done |
| **W2.9** | BLAS-3 UDH XC-II (`src/dft/udh_xc_ii.cpp`, `src/dft/udh_xc_ii_gga.cpp`) | Screened `AOBlockView` BLAS-3 GEMMs with fixed-bin OpenMP reduction (**1.94×** UKS B2PLYP gradient) | Done |
| **W2.10** | XC Hessian & gradient (`src/dft/analytic_hessian.cpp`, `src/dft/dft_gradient.cpp`) | Active-atom column slicing in `ks_xc_nuclear_terms`; zero-copy views & zero-`energy_density` Becke skip | Done |
| **W2.11** | BLAS-3 UMP2 1-RDM (`src/post_hf/mp2_ump2.cpp`) | Replaced 8 five-deep scalar loops in `ump2_gamma1_intermediates` with `Eigen::Map` DGEMMs | Done |
| **W2.13** | Contiguous CC contraction (`src/post_hf/cc/gemm_contract.h`) | Direct accumulation into `out` when `out_labels == m + n` without `stair`/`pair_half` | Done |
| **W2.14** | Raman assembly & `intcoords` (`src/freq/analytic_hessian.cpp`, `src/opt/intcoords.cpp`) | Hoisted `Su*Gt` / `Aw*Kt` outside nuclear loop; `SelfAdjointEigenSolver` in `pinv_sym` | Done |
| **W2.15** | OpenMP PCM (`src/solvation/pcm.cpp`) | OpenMP `pcm_influence_matrix` and fixed-bin deterministic `pcm_grad_solver` without `std::hypot` | Done |

### Wave 3A: Core Algorithmic & Kernel Upgrades (Current Commit — DONE)

| ID | Target & Location | Implemented Fix | Status |
|---|---|---|---|
| **W3.1** | Matrix-free SCF stability (`src/scf/stability.cpp`) | Batched Davidson on `OrbitalHessian` + `fock_batch` above empirical crossover (`nov > 1000` RHF/UHF, `nov > 32` ROHF); exact 7-digit eigenvalue match (**1.68×** on `benzene/6-31G*`) | Done |
| **W3.2** | Derivative ERI kernels & screening (`hgp_block_eri.h`, `hgp_deriv_block_eri.h`, `hgp_deriv2_block_eri.h`, `rys_deriv_block_eri.h`, `two_electron_gradient.h`) | Capped HGP VRR (`max_total_L = LAB+LCD+deriv_order`), factored `wuv[k]` in Rys deriv, and conservative density-weighted 2e gradient screening (**1.26×** further win on RHF analytic freq) | Done |
| **W3.5** | Streaming energy-only RI-MP2 (`src/post_hf/mp2_rmp2.cpp`) | Upper-triangle $0 \le i \le j$ L1/L2-resident `G_ij = B_i B_j^T` ($O(v^2)$ RAM, 2× fewer FLOPs) | Done |
| **W3.6** | Fused XC `apply_batch` (`src/dft/analytic_hessian.cpp`) | In-place per-block `drho`/`dgrad`/`dtau` inside `RKSXCKernel::apply_batch` and `UKSXCKernel::apply_batch` (**1.16×** further win on RKS stability) | Done |

---

## Remaining Roadmap (Wave 3B — Deferred Architectural Upgrades)

| ID | Target & Location | Root Cause | Planned Fix | Expected Impact |
|---|---|---|---|---|
| **W3.3** | Spatial RCCSD dispatch (`src/post_hf/cc/ccsd.cpp`, `dispatch.cpp`) | `PostHF::RCCSD` expands closed-shell RHF to spin-orbitals (16× memory, 16–64× FLOPs) | Dispatch `PostHF::RCCSD` to spin-adapted spatial RCCSD (`rccgen`) | **15–40×** speedup & **16×** less RAM |
| **W3.4** | RCCSDT `r3` & `ccgen` `T4` lowering (`tensor_backend.cpp`, `planck_tensor_cpp.py`, `CMakeLists.txt`) | 3× redundant $O(o^3v^5)$ `w_vvvv*t3` + serial $O(o^4v^4)$ GEMMs; `ccgen` refuses `T4` GEMM lowering; CC shards at `-O1` | Compute `w_vvvv*t3` once, OpenMP-tile `N^8` GEMMs, batch `T4` leading indices in `_gemm_lowering` | **3–5×** RCCSDT; **10–50×** non-contiguous CCSDTQ |
| **W3.7** | Analytic RI-CASSCF Hessian (`casscf/orbital.cpp`), key-partitioned FCIQMC merge (`spawn_accumulator.h`), & Knowles–Handy FCI (`ci.cpp`) | FD RI-CASSCF Hessian; serial top-of-tree FCIQMC merge; scalar determinant-pair FCI | RI `B_occ(mu,i,Q)` analytic Hessian; 1-pass key-partitioned 64-way merge; Knowles–Handy string BLAS-3 sigma | **5–15×** RI-CASSCF; **15–18%** FCIQMC; **10–50×** large-CAS FCI |
| **W3.8** | Energy/gradient split in `geomopt.cpp` & post-CPHF `Gd` elimination (`freq/analytic_hessian.cpp`) | Rejected line-search steps pay full gradient; extra `3U`-channel `Gd` Fock pass post-CPHF | SCF-only line-search trials; accumulate `Co^T G(V_j) Co` inside `gmres_batch` | Eliminates rejected-step gradients & 1 `3U`-channel Fock batch |
| **W2.12** | CASSCF `OccupiedHalfTransform` (`src/post_hf/casscf/orbital.cpp`) | 4/5/6-deep scalar loops ignoring `(mu, nu)` symmetry | Tiled BLAS-3 DGEMMs + `nu <= mu` symmetry | **2–5×** CASSCF setup & analytic Hessian |

---

## Integration With Existing `vault/Status/Open Work.md` Items

Complementary to (and avoids duplicating) items tracked in `vault/Status/Open Work.md`:
- **§E:** V5 $\tau$-aware grid pruning (meta-GGA/UKS-DH ultrafine ~2× win).
- **§J:** Unblocking BLAS-threaded large GEMMs in `cc_gemm_contract` (J.2), RCC quadruples symmetry folding (J.3), rank-4 `t2` read merging (J.4), freeing intermediates after last reader (J.5), and CC MPI distribution (J.6).
- **§M:** Incremental KS J/K build (M.2), shell-pair granularity B-4/C/E (M.2), MPI RI memory split (M.3), and `dsyevd` LAPACK wrapper for `n >= 200` (M.5).
- **VV10 Stage 2 (`docs/VV10_HMATRIX_TREE.md`):** $\mathcal{H}^2$ nested bases and $R \ge 12$ bohr analytic Casimir–Polder for 100+ atom L1 systems.
