# Hierarchical Tree-to-Tree $\mathcal{H}$-Matrix for `VV10Kernel`

Scoped, **Stage 1 implemented, and verified 2027-01-02**. Follow-up to
`docs/VV10_RESPONSE_SCOPE.md` (Part B).

## Problem Solved

The initial `VV10Kernel` tested admissibility only between leaf pairs
$(L_a, L_b)$, giving $O(L^2)$ far-field blocks. On Benzene L1 (40,104 active
points, $L = 313$ leaves), that produced ~30,400 leaf-pair blocks (~2.8 GB of
$(U, V)$ factors) plus `nthreads` full copies of `Y_far_threads` (~277 MB at
$k=36$, 8 threads), saturating memory bandwidth (`19.98 s` at $k=18$ vs.
`6.48 s` for L1 direct).

## Implemented Design (Stage 1)

Implemented in `src/dft/vv10_kernel.h` and `src/dft/vv10_kernel.cpp`:

1. **Full binary cluster tree (`ClusterNode`).** Retains all internal nodes over
   the contiguous reordered active-point array (`[begin, end)`, `left`, `right`,
   `depth`, bounding box, diameter), with zero point duplication.
2. **Top-down symmetric block-cluster traversal (`classify_pair(u, v)`,
   $u \le v$).** Tests $\max(\text{diam}(u), \text{diam}(v)) \le
   \eta\,\text{dist}(u, v)$ ($\eta = 1.0$) on parent nodes first so entire
   admissible subtrees compress into a single block ($O(L \log L)$ blocks).
   Inadmissible leaf pairs go to `near_pairs`.
3. **Symmetric pivoted ACA with memory budget (`max_far_memory_mb = 512`).**
   Far candidates are sorted by descending point-pair count $|u| \cdot |v|$ so
   the highest-payoff parent blocks are compressed first (`far_field_tol = 1e-4`,
   `max_far_rank = 64`). Any non-converged or over-budget block is demoted to
   near-field leaf tiles via `emit_leaf_pairs`, guaranteeing `far_memory_bytes
   <= max_far_memory_mb` and exact symmetry ($K_{uv} = U_{uv} V_{uv}^T$,
   $K_{vu} = V_{uv} U_{uv}^T$).
4. **Depth-grouped single-buffer `Y_far`.** Nodes at the same tree depth have
   strictly disjoint `[begin, end)` ranges. `apply_batch` loops over tree depths
   and parallelizes across nodes at each depth, accumulating all incident
   far-field BLAS-3 GEMMs into one `Y_far` buffer (`3 * na * k`, ~8× less scratch
   RAM than `nthreads` thread-local buffers), lock-free and deterministic at any
   thread count.

## Measured Results (Before vs. After)

Measured with `./build/planck-dft-vv10-kernel --benchmark` (ωB97M-V, fp64,
OpenMP, `density_threshold = 1e-6`):

| System (Level 1) | Mode | Far blocks | Far RAM | Prepare | $k=1$ | $k=18$ | $k=36$ | $\delta^2 E[0]$ (meV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Water Dimer (17,566 pts) | L1 direct | 0 | 0 MB | 0.136 s | 0.176 s | 1.553 s | 2.656 s | +0.27805 |
| Water Dimer (17,566 pts) | **L1 tree-to-tree** | 3,935 | 263.4 MB | 0.171 s | **0.136 s** | **1.173 s** | **1.888 s** | +0.27805 |
| Methane Dimer (26,806 pts) | L1 direct | 0 | 0 MB | 0.430 s | 0.534 s | 4.431 s | 6.306 s | +4.31307 |
| Methane Dimer (26,806 pts) | **L1 tree-to-tree** | 3,887 | 421.4 MB | 0.405 s | **0.327 s** | **2.936 s** | **5.031 s** | +4.31307 |
| Benzene (40,104 pts) | L1 direct | 0 | 0 MB | 0.767 s | 1.042 s | 6.758 s | 15.538 s | +11.63436 |
| Benzene (40,104 pts) | L1 flat leaf-to-leaf (before) | ~30,400 | ~2,800 MB | 2.519 s | 14.114 s | 19.983 s | 24.574 s | +11.63440 |
| Benzene (40,104 pts) | **L1 tree-to-tree (after)** | **1,972** | **512.0 MB** | **2.000 s** | **0.835 s** | **5.767 s** | **12.327 s** | **+11.63436** |

Key outcomes on Benzene L1:
- **16.9× faster** at $k=1$ (`0.835 s` vs. `14.114 s`) and **3.46× faster** at
  $k=18$ (`5.767 s` vs. `19.983 s`) compared to flat leaf-to-leaf.
- Strictly faster than L1 direct across every batch size (`0.84 s` vs. `1.04 s`
  at $k=1$, `5.77 s` vs. `6.76 s` at $k=18$, `12.33 s` vs. `15.54 s` at $k=36$)
  with `0.00000 meV` error.
- Far-field storage capped cleanly at `512.0 MB` (down from ~2.8 GB).

## Verification Gates (`planck-dft-vv10-kernel`)

| Gate | Measured | Status |
|---|---|---|
| Water L0 central FD of `evaluate_vv10` vs. `VV10Kernel::apply` | `1.084e-9` rel. | **PASS** |
| Water L0 direct symmetry $\lvert\langle a \mid K \mid b\rangle - \langle b \mid K \mid a\rangle\rvert$ | `3.659e-21` | **PASS** |
| Water dimer L0 octree symmetry $\lvert\langle a \mid K \mid b\rangle - \langle b \mid K \mid a\rangle\rvert$ | `5.277e-22` | **PASS** |
| Water dimer L0 octree vs. direct | `0.000003 meV` (`0.48 MB`) | **PASS** |
| Water dimer `max_far_memory_mb = 1` fallback | `0.48 MB`, `0.000003 meV`, sym `5.39e-22` | **PASS** |
| Water L1 vs. L3 across valence orbital pairs | `0.001458 meV` | **PASS** |

## Future Work (Stage 2, optional for 100+ atom systems)

- **$\mathcal{H}^2$ nested cluster bases:** share one column basis $U_u$ per tree
  node across all incident far blocks ($K_{uv} \approx U_u S_{uv} U_v^T$),
  reducing storage from $O(N \log N)$ to strict $O(N)$.
- **Asymptotic Casimir–Polder ($R \ge 12$ bohr):** replace ACA with the exact
  analytic rank-1-per-frequency Casimir–Polder polarizability operator (8–12
  Gauss–Legendre nodes, zero ACA setup cost).
