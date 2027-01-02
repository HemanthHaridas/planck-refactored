# Scope: Repo-Wide Physics-Conserving Optimization Campaign

Scoped 2027-01-02 from a full-repository audit across `src/integrals/`,
`src/basis/`, `src/symmetry/`, `src/scf/`, `src/gradient/`, `src/freq/`,
`src/opt/`, `src/solvation/`, `src/populations/`, `src/dft/`, `src/post_hf/`,
`python/ccgen/`, `src/base/`, and `CMakeLists.txt`.

## Ground Rules (Physics Conservation & Verification)

Every optimization in this campaign must preserve **exact physics**:
1. **No uncontrolled approximations:** Exact energies, analytic gradients,
   analytic Hessians, excitation energies, polarizabilities, amplitudes, and
   rotational/translational invariances are preserved to existing test tolerances
   (typically `≤ 1e-10 Eh` energies, `≤ 1e-9 Ha/Bohr` gradients, `< 1e-13`
   operator symmetry).
2. **Thread-count determinism:** Where Planck enforces bitwise thread-count
   invariance (DFT grids, XC/VV10 kernels, FCIQMC spawn merge, CC contractions),
   optimizations must preserve fixed reduction order (e.g., `fixed_bin_count`,
   depth-grouped disjoint slices, or ascending-bin left-folds).
3. **Respect settled negative results (`docs/ERI_FOCK_BLAS_SCOPE.md`):** Do not
   re-attempt BLAS inside ERI kernels, direct-SCF Fock digestion via BLAS,
   single-density conventional `_compute_fock_rhf` via `dsymv`, dense `dgemm`
   for cart-to-sph ERI transforms, or recursive CC operator definitions.
4. **Benchmark-gated landing:** Every wave lands with before/after wall-time
   measurements on representative systems and passes the full regression + build
   contract suites (`check_build_contracts.py`, `test_*_build_ownership.py`).

---

## Wave 1: Zero-Risk Waste Eliminations (Effort: S, Immediate High ROI)

Pure redundant-work removals and compiler/solver fixes with tiny diffs and exact
mathematical equivalence.

| ID | Target & Location | Root Cause | Physics-Conserving Fix | Expected Impact |
|---|---|---|---|---|
| **W1.1** | `DFT::Response::gmres()` (`src/base/response_gmres.h:57,80,104`, `src/dft/dh_zvector.h:73`) | Evaluates `A·0` + `A·x` **twice** per iteration (`2k+2` Fock/XC passes instead of `k+1`) across RMP2, UMP2, ROMP2, and RKS/UKS DH Z-vector | Mirror `gmres_batch()`: skip `A·0`, track `r = b - (ax0 + AZ*y)`, run 1 confirmation pass at convergence (update 4 action-count asserts in `tests/{dh,udh}_zvector.cpp`) | **~2.0×** all single-RHS CPHF & Z-vector solves |
| **W1.2** | Duplicate RMP2 run (`src/post_hf/dispatch.cpp:47,152`) | Runs full $O(N^5)$ `rmp2_kernel` **twice** per RMP2 single point solely to print natural orbitals | Retain `std::optional<RMP2Result>` from line 47 and pass to `rmp2_make_natural_orbitals` | **2.0×** every RMP2 / RI-RMP2 single point |
| **W1.3** | Redundant XC + VV10 pass in KS response setup (`src/dft/ks_response.cpp:253–290`) | Calls `evaluate_current_density_and_xc` (full grid + Libxc + $O(N^2)$ VV10) only to read 3 static exchange coefficients | Read coefficients directly from `exchange_functional` (`O(1)`, as `tddft.cpp:253` does) | Eliminates full XC + VV10 pass at TDDFT/stability/CPKS startup |
| **W1.4** | Redundant field CPHF in IR-only analytic Hessian & static Raman (`src/freq/analytic_hessian.cpp:693–759,827`) | Runs 3-column field CPHF + Fock batch even when `raman == false`; recomputes `Gl == GPf` in static Raman | Report nuclear-route `A_nuc` directly when `!raman` (gate field interchange check behind diagnostic flag); reuse `GPf` for `Gl` | **15–20%** total wall time on analytic frequencies |
| **W1.5** | Unhoisted `O(N^3)` DGEMM in RI derivative Fock (`src/post_hf/ri/ri_eri.cpp:2875`) | `W = *Dk * YP` is recomputed 3× inside `for (q = 0..2)` despite no `q` dependence | Hoist `W` outside `q` loop; reuse `_ri_j3c` when Cartesian | **3×** RI derivative-Fock exchange pass |
| **W1.6** | Spherical skeleton ERI $O(N^5)$ per-iter transform (`src/symmetry/skeleton_eri.h:283–319,364–378`) & `spherical.cpp` Step 4 (`src/basis/spherical.cpp:389–401`) | Transforms full 4-index ERI tensor every SCF iteration; `spherical.cpp` Step 4 scans >98% zeros in block-diagonal `C` | Lift $P_{\text{cart}} = C^T P_{\text{sph}} C$ ($O(N^3)$), contract, project $G_{\text{sph}} = C G_{\text{cart}} C^T$; precompute CSR nonzeros of `C` | **10–100×** spherical non-Abelian SCF; **3–8×** spherical ERI transform |
| **W1.7** | Unbatched KS stability Davidson (`src/dft/ks_response.cpp:79–85`) & unpreconditioned SOSCF (`src/scf/scf.cpp:410`, `aug_hessian.cpp:277`) | Stability evaluates trial vectors 1-by-1 instead of `op_batch`; SOSCF passes `precond = nullptr` and re-evaluates `h_op(best_x)` on restart | Pass `op_batch` to `davidson_lowest_eigenpairs`; pass diagonal preconditioner `eps_a - eps_i` and cache `best_Hx` in SOSCF | **3–6×** KS stability; **1.5–3×** fewer SOSCF Fock builds |
| **W1.8** | Unfused J+K ERI sweeps in DH/UDH Z-vector (`src/dft/dh_pt2_gradient.cpp:732–756`, `udh_ks_response.cpp:74–99,177–186`) | Runs 2–3 separate ERI sweeps per Z-vector iteration instead of 1 fused pass | Use existing `paired_coulomb_exchange` (RDH) and 3-channel `_compute_2e_fock_batch` (UDH) | **2–3×** faster 2e work per DH/UDH Z-vector iter |
| **W1.9** | Miscellaneous zero-risk waste (`gradient.cpp`, `two_electron_gradient.h`, `os.cpp`, `hessian.cpp`, `analytic_hessian.cpp`, `tddft.cpp`) | Dead `build_pair_schwarz_table` under RI-JK; missing 1-center quartet skip in 2e gradients/Hessians; wasted `V_rxn` in `pcm_gradient`; reference SCF+grad rerun in `hessian.cpp:610`; correlation Libxc calls on combined functionals; `tddft.cpp:145` full grid rebuild | Gate Schwarz on `!_ri_jk`; skip `atom_A==B==C==D`; cache `apparent_charges`; snapshot/restore reference in `hessian.cpp`; guard `!is_combined_exchange_correlation()`; pass optional `PreparedSystem*` into `run_linear_response` | **1.2–2×** across gradients, PCM, semi-num Hessians, and TDDFT startup |
| **W1.10** | Build & compiler flags (`CMakeLists.txt:47–57`, `cmake/PlanckPolicyLibraries.cmake`) | Missing `-DNDEBUG` when `CMAKE_BUILD_TYPE` is unset; missing `-fno-math-errno`; no opt-in SIMD/LTO; `libmsym` builds at `-O0` | Add `-DNDEBUG` to default `-O3`, add `-fno-math-errno` (exact IEEE-754, unblocks `sqrt`/`exp`/`log` SIMD), add opt-in `PLANCK_ARCH` (`portable`/`native`/`x86-64-v3`) and `PLANCK_LTO` (excluding `planck_cc_generated`); add runtime oversubscription warning for pthreads-BLAS / MPI+OpenMP | **1.2–2.0×** on x86_64 ERI/DFT/Eigen kernels |

---

## Wave 2: Caching, BLAS-3 Vectorization, & OpenMP Scaling (Effort: S–M)

Eliminates repeated setup work, replaces scalar $O(N^4)/O(N^5)/O(N^6)$ loops with
BLAS-3 GEMMs, and parallelizes remaining serial bottlenecks.

### 2A. Integrals, RI & Symmetry
| ID | Target & Location | Root Cause | Physics-Conserving Fix | Expected Impact |
|---|---|---|---|---|
| **W2.1** | Cached + parallel shell-block Schwarz table (`screening.cpp:77`, `rys.cpp:2059`, `hgp.cpp:1595`, `os.cpp:2317,2525,3242`, `fused_fock.h`) | Recomputed serially per Cartesian AO pair on every SCF, CPHF, CPKS, TDDFT, and Z-vector pass | Cache `Q` + `FusedShellGroup` metadata per geometry; parallelize with OpenMP and evaluate diagonal shell blocks `(AB|AB)` once via `auto_block_kernel()` | **10–30%+** across direct SCF, response, and Hessians |
| **W2.2** | RI-K unpack caching & unit-stride `build_ri_j` (`ks_potential.cpp:387`, `fock_build.cpp:63`, `ri_eri.cpp:3160,3196,3280`) | Unpacks full $O(N_{\text{aux}} N_{\text{bas}}^2)$ tensor on every SCF/Fock-batch/CASSCF call; strided row reads in `build_ri_j`; retains both `_ri_j3c` and `_ri_pair_factors` | Unpack in `chunk`-sized slices or cache unpacked `B_Q` per geometry; batch RI-J/K across channels in `fock_batch`; column-tile `build_ri_j`; free `_ri_j3c` once fitted | **1.5–5×** RI-JK SCF, response, & CASSCF; **~50%** less RI RAM |
| **W2.3** | `_compute_derivative_fock` & `eri_hessian_from_gamma` (`src/integrals/os.cpp:2288–2647`) | 12× redundant `distinct_eri_orbit` per quartet; `n_bins = 1` serial collapse at `natoms >= 30`; 6-deep 1296-iter `scatter` loop | Compute orbit once + merge coincident atoms; atom-partitioned / chunked reduction instead of 256 MiB `n_bins` cap; direct 12×12 translational completion | **1.3–2×** (up to `n_threads×` on 30+ atom analytic Hessians) |
| **W2.4** | Stored ERI & integral-transform cleanups (`rys.cpp:1441,1766`, `hgp.cpp:1425`, `integrals.cpp:150,285,364`, `ecp.cpp:86,146,274`, `low_l_eri.h:228`) | Full ket sweep & per-quartet orbit alloc in `_compute_2e_auto`; per-iter `T2/T3` alloc & missing bra/ket symmetry in `integrals.cpp`; unhoisted `D_norm` in `ecp.cpp`; per-call slot decoding in `ClosedFormBlockKernel` | Start `ket = first_pair_of[...]`, reuse thread-local orbit/`T2`/`T3`; route `transform_eri_internal` via `pair_half`; deduplicate symmetric `transform_eri_ri`; hoist `D_norm` in `ecp.cpp`; static slot table in `low_l_eri.h` | **1.3–4×** on stored ERI, transforms, and ECP Hessians |

### 2B. DFT Grid, Libxc, VV10 & Double Hybrids
| ID | Target & Location | Root Cause | Physics-Conserving Fix | Expected Impact |
|---|---|---|---|---|
| **W2.5** | Becke grid weights (`src/dft/base/grid.h:238–292,600`) | Per-point heap `std::vector` + $O(N_{\text{atoms}}^2)$ `sqrt` and `treutler_becke_adjustment` recomputed at every grid point | Precompute `inv_Rij[i,j]` and `aij[i,j]` once; thread-local `weights`/`dist` buffers ($N$ sqrts/point) | **5–15×** Becke grid setup |
| **W2.6** | Chunked OpenMP Libxc (`xc_grid.cpp:254`, `analytic_hessian.cpp:117,536`, `udh_xc_ii*.cpp`) | Serial full-grid Libxc calls + duplicate `pack_rho/sigma/tau` | Partition `npoints` into 1024-point OpenMP chunks with thread-local pack buffers (bitwise thread-count invariant) | **3–8×** XC functional evaluation (huge on meta-GGAs) |
| **W2.7** | Shell-by-shell AO/Hessian/3rd-deriv grid evaluation (`src/dft/ao_grid.h:33–583`) | Evaluates 1 Cartesian AO at a time (3–15× redundant `exp`); no shell-extent vs. block bounding-sphere prescreening; 2× peak RAM in `blk_scratch` | Share radial contractions $S_0, S_1(, S_2)$ across shell components; conservative bounding-sphere prescreening (exact `m > tol` check preserved); eliminate double buffering | **4–10×** AO grid/Hessian eval; **2×** lower peak RAM |
| **W2.8** | SCF `evaluate_vv10`, `compute_vv10_coordinate_gradient`, & `vv10_kernel.cpp` near-field (`xc_grid.cpp:679`, `dft_gradient.cpp:727`, `vv10_kernel.cpp:691,946`) | 3–4 divisions/pair in scalar inner loops; `vv10_kernel.cpp` near-field dynamic thread reduction breaks bitwise thread-count invariance and allocates `nthreads` full buffers | Exact algebraic 1-division identity (`inv = 1/(g*gp*gt)`) + outer-4 SIMD tiling; group `vv10_kernel.cpp` near-field by target leaf / fixed bins (deterministic + `1×` memory) | **2–8×** SCF/gradient/response VV10 + restored thread determinism |
| **W2.9** | Screened-block BLAS-3 rewrite of UDH & RDH XC-II (`udh_xc_ii.cpp`, `udh_xc_ii_gga.cpp`, `dh_pt2_gradient.cpp:1085–1645`, `ao_grid.h:629`) | Dense unscreened `sum_dense_ao_blocks`; 36× scalar `O(nb^2)` loops per point in UDH GGA; 3 redundant full-grid + AO-Hessian passes in RDH | Screened `AOBlockView` + block-level BLAS-3 GEMMs (`Phi*P_sub`, `G_g*P_sub`, `Phi*D_sub`, `G_g*D_sub`) fused into a single pass (matching `xc_nuclear_gradient`) | **10–300×** UDH & RDH XC-II gradients |
| **W2.10** | `ks_xc_nuclear_terms` (`analytic_hessian.cpp:893–1003`) & `xc_nuclear_gradient` (`dft_gradient.cpp:222,480`) | Zero-padded `masked()` matrices do `natoms×` redundant GEMM work; per-point heap `MatrixXd` in `becke_partition_owner_derivatives` even when `energy_density == 0` | Active-atom column slicing + batched `ncoord` GEMMs in `ks_xc_nuclear_terms`; zero-copy `blk.phi/grad`, skip zero `energy_density`, in-place Becke derivative accumulation | **5–20×** analytic KS XC Hessian; **2–5×** XC nuclear gradient |

### 2C. Post-HF, Hessians, Opt, PCM & Properties (BLAS-3 & Threading)
| ID | Target & Location | Root Cause | Physics-Conserving Fix | Expected Impact |
|---|---|---|---|---|
| **W2.11** | Scalar $O(N^5)$ MP2 & DH-PT2 contractions (`mp2_ump2.cpp:240`, `mp2_gradient.cpp:458,945`, `dh_pt2_gradient.cpp:404,555`, `dh_integrals.cpp:173,438`, `mp2_rmp2.cpp:307`) | Serial 5-deep scalar loops with strided cache misses for `ump2_gamma1_intermediates`, `imat_ao`, and DH-PT2 density/Eq. 40; redundant RKS spin-block transforms; 5×-`N^4` RAM in `rmp2_make_rdm2` | `Eigen::Map` BLAS-3 DGEMMs + OpenMP fixed-bin reduction; reuse identical spin blocks in RKS DH; `mu`-slab back-transform in `rmp2_make_rdm2` | **20–100×** UMP2 1-RDM & dense MP2 Lagrangian; **2–50×** DH-PT2 |
| **W2.12** | CASSCF `OccupiedHalfTransform` & analytic Hessian (`src/post_hf/casscf/orbital.cpp:277,367,544,601`) | 4/5/6-deep scalar loops ignoring `(mu, nu)` symmetry | Tiled BLAS-3 DGEMMs + `nu <= mu` symmetry | **2–5×** CASSCF setup & analytic Hessian |
| **W2.13** | CC MO block caches (`mo_blocks.cpp:33`, `tensor_backend_state.cpp:120`, `ucc_blocks.cpp:250`) & `cc_gemm_contract` (`gemm_contract.h:369`) | Re-transforms `oooo..vvvv` already inside `blocks.full`; separate `ovov`/`ovvo`; unconditional `prod` alloc + scatter even when `out` is contiguous | Slice `blocks.full`; share bra half-transforms; fast-path contiguous `out` in `cc_gemm_contract` (zero `prod` alloc, zero scatter) | **2–3×** CC integral prep; **1.3–2×** & lower RAM in generated CC |
| **W2.14** | Raman MO assembly, ROHF `comm(n, M)`, & `intcoords.cpp` (`freq/analytic_hessian.cpp:836`, `orbital_hessian.cpp:169`, `intcoords.cpp:178`) | 18–36 dense `O(N^3)` matmuls per coord in Raman; dense `nmo×nmo` diagonal-matrix commutator in ROHF; `O(nq^3)` `JacobiSVD` on redundant `B B^T` | Hoist `Su*Gt` + `cwiseProduct().sum()`; $O(N^2)$ block commutator for 0/1 diagonal `n`; solve `(B^T B)^+ (B^T r)` via `3N×3N` eigensolve | **10–50×** Raman assembly; **50–500×** IC transforms on 50+ atom systems |
| **W2.15** | Serial PCM & ESP loops (`src/solvation/pcm.cpp:327–426`, `src/populations/esp.cpp:47,91,415,502`) | Single-threaded `O(n_tess^2)` PCM influence/gradient loops using `std::hypot`; serial `O(n_pts·n_tess)` PCM-ESP & `A^T A` | `#pragma omp parallel for` with binned reduction; `sqrt(a*a+b*b)`; pre-stored SoA tesserae; `selfadjointView<Lower>().rankUpdate` | **~N_threads×** PCM setup, gradients, and ESP/RESP |

---

## Wave 3: Core Algorithmic & Kernel Upgrades (Effort: M–L)

Deep structural wins that change asymptotic scaling or unlock major throughput
on medium-to-large molecules.

| ID | Target & Location | Root Cause | Physics-Conserving Fix | Expected Impact |
|---|---|---|---|---|
| **W3.1** | Matrix-free RHF/UHF/ROHF stability (`src/scf/stability.cpp:285–598`) | Materializes $O(N^4)$ ERI + dense $O(N^4)$ response matrix and runs $O(N^6)$ dense eigensolve (ROHF runs `nov` unbatched Fock builds) | Matrix-free batched Davidson on `OrbitalHessian::apply_pair` with `eps_a - eps_i` preconditioner | **10–1000×** speedup; eliminates $O(N^4)$ OOM |
| **W3.2** | Derivative ERI kernels (`hgp_deriv_block_eri.h`, `hgp_deriv2_block_eri.h`, `rys_deriv_block_eri.h`, `os.cpp:1908–2145`, `two_electron_gradient.h:205`) | HGP 1st/2nd derivs compute dead VRR corners + 1–2 excess Boys orders + uncached `offset()`; Rys deriv recomputes `wuv[k]` 3× + excess bra VRR; 1e derivs run 6–48× Boys/VRR per atom; 2e gradients lack density-weighted block screening | Cap HGP VRR at `M = LAB + LCD + deriv_order` + cache offsets; factor `wuv[k]` + bra-capped Rys deriv; translational invariance $\partial_B V = -\partial_A V - \partial_C V$ + single VRR in 1e derivs/Hessian; add `qmax_P * qmax_Q * gamma_max < tol_eri` screening | **1.3–2.0×** 2e gradients & analytic Hessians; **2–15×** 1e derivs/Hessian |
| **W3.3** | Spatial RCCSD dispatch (`src/post_hf/cc/ccsd.cpp`, `dispatch.cpp`) | `PostHF::RCCSD` expands closed-shell RHF to spin-orbitals (16× memory, 16–64× FLOPs) | Dispatch `PostHF::RCCSD` to spin-adapted spatial RCCSD (`rccgen` / Stanton–Gauss spatial equations) | **15–40×** speedup & **16×** less RAM |
| **W3.4** | RCCSDT `r3` deduplication & `ccgen` `T4` lowering (`tensor_backend.cpp:1805–1990`, `planck_tensor_cpp.py:1025`, `CMakeLists.txt:939`) | 3× redundant $O(o^3v^5)$ `w_vvvv*t3` + serial $O(o^4v^4)$ GEMMs + 17 heap allocs/triple in RCCSDT; `ccgen` refuses `T4` GEMM lowering; CC shards forced to `-O1` | Compute `w_vvvv*t3` once (or `i>=j>=k`), OpenMP-tile `N^8` GEMMs, hoist scratch; batch `T4` leading indices in `_gemm_lowering`; benchmark `-O1 -ftree-vectorize` / `-O2` on 1.4 MB shards | **3–5×** RCCSDT; **10–50×** non-contiguous CCSDTQ |
| **W3.5** | Streaming energy-only RI-MP2 (`mp2_internal.cpp:193,299`) & low-rank RI derivative Fock (`ri_eri.cpp:2875,2931`) | Energy-only RI-MP2 materializes symmetric `ovov` Gram (2× FLOPs, $O(o^2v^2)$ RAM); RI deriv-Fock uses dense $O(N^3)$ instead of rank-$n_{\text{occ}}$ density factors | Stream `0 <= i <= j` L1-resident `G_ij = B_i B_j^T`; apply `symmetric_low_rank` + batched `K2` in `build_ri_derivative_fock` | **2×** FLOPs & **10–100×** less RAM in RI-MP2; **3–10×** RI deriv Fock |
| **W3.6** | Fused per-block trial densities in XC/VV10 `apply_batch` (`analytic_hessian.cpp:175,591`, `vv10_kernel.cpp:895`) | Evaluates `k` trial densities in `k` separate full-grid passes & `k` full-grid allocations (capping TDDFT batch size) | Compute `drho`/`dgrad` inside the single screened-block loop for all `k` vectors at once | **1.5–3×** batched XC response + removes TDDFT batch cap |
| **W3.7** | Analytic RI-CASSCF Hessian (`casscf/orbital.cpp:620`), key-partitioned FCIQMC merge (`spawn_accumulator.h:260`), & Knowles–Handy FCI (`ci.cpp:473`) | RI-CASSCF uses finite-difference Hessian (4 RI-Fock builds/action); FCIQMC 6-level merge hits serial top-of-tree (22% of 8-thread runtime); FCI enumerates scalar determinant pairs with hash lookups | Add RI `B_occ(mu, i, Q)` for exact analytic RI-CASSCF Hessian; 1-pass key-range-partitioned 64-way tournament merge (exact bitwise ascending-bin order); Knowles–Handy string-based BLAS-3 FCI sigma | **5–15×** RI-CASSCF; **15–18%** total 8-thread FCIQMC; **10–50×** large-CAS FCI |
| **W3.8** | Energy/gradient split in `geomopt.cpp` line search & post-CPHF `Gd` elimination (`freq/analytic_hessian.cpp:1173`) | Rejected line-search steps pay full analytic gradient; analytic Hessian runs post-CPHF `3U`-channel `Gd` Fock pass | Evaluate SCF energy only on line-search trials (restore accepted density on retry); accumulate `Co^T G(V_j) Co` inside `gmres_batch` | Eliminates rejected-step gradients; saves 1 full `3U`-channel Fock batch per Hessian |

---

## Integration With Existing `vault/Status/Open Work.md` Items

This campaign is complementary to (and avoids duplicating) items already tracked
in `vault/Status/Open Work.md`:
- **§E:** V5 $\tau$-aware grid pruning (meta-GGA/UKS-DH ultrafine ~2× win).
- **§J:** Unblocking BLAS-threaded large GEMMs in `cc_gemm_contract` (J.2),
  RCC quadruples symmetry folding (J.3), rank-4 `t2` read merging (J.4),
  freeing intermediates after last reader (J.5), and CC MPI distribution (J.6).
- **§M:** Incremental KS J/K build (M.2), shell-pair granularity B-4/C/E (M.2),
  MPI RI memory split (M.3), and `dsyevd` LAPACK wrapper for `n ≳ 200` (M.5,
  also applicable to the `naux × naux` RI metric eigensolve in `ri_eri.cpp:988`).
- **VV10 Stage 2 (`docs/VV10_HMATRIX_TREE.md`):** $\mathcal{H}^2$ nested bases
  and $R \ge 12$ bohr analytic Casimir–Polder for 100+ atom L1 systems.

## Recommended Execution Order

1. **Sprint 1 (Wave 1, ~2–3 days):** Land W1.1–W1.10 in small, independently
   tested PRs. Immediate **2×** wins on RMP2 and all single-RHS CPHF/Z-vector
   solves, **15–20%** on analytic frequencies, **3–6×** on KS stability,
   **10–100×** on spherical skeleton SCF, and **1.2–2×** from `-fno-math-errno`
   + opt-in SIMD.
2. **Sprint 2 (Wave 2, ~1–2 weeks):** Land cached/parallel Schwarz (W2.1),
   RI-K unpack caching + batched `fock_batch` (W2.2), chunked OpenMP Libxc +
   Becke + shell-based AO evaluation (W2.5–W2.7), 1-div/deterministic VV10
   (W2.8), BLAS-3 UDH/RDH XC-II & MP2 Lagrangians (W2.9–W2.11), and OpenMP
   PCM/ESP (W2.15).
3. **Sprint 3 (Wave 3, ongoing):** Matrix-free SCF stability (W3.1), capped-VRR
   HGP/Rys derivative ERI kernels (W3.2), spatial RCCSD & RCCSDT/CCSDTQ
   lowering (W3.3–W3.4), streaming RI-MP2 (W3.5), fused `apply_batch` (W3.6),
   and RI-CASSCF / FCIQMC / FCI upgrades (W3.7).
