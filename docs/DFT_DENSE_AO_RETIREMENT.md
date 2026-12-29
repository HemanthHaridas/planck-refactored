# Does any DFT path still need whole-grid dense AO arrays?

No, since 2026-12-29. Every grid consumer runs on the screened per-block AO
grid (`ScreenedAOGrid`, `src/dft/ao_grid.h`). `PreparedSystem::dense_ao()` is
gone, and so are the whole-grid AO Hessian of the DH XC-II term and the f_xc
kernels' private copy of the AO arrays. This was "AO screening stage 2" of
`docs/DFT_DEFAULT_GRID_SCOPE.md`, which said it was not needed until a
measurement asked for it. The RI-DH baseline (`docs/RI_DH_GRADIENT_SCOPE.md`)
was that measurement: the peak memory of a DH gradient was the AO grid, not
the ERI tensor.

## The rule

A grid consumer reads the screened blocks, one of two ways:

- **On the kept AOs** of each block (`AOBlockView`): gather the density on
  the block's columns, scatter the result back. The SCF density, XC matrix,
  KS XC gradient and, now, the f_xc kernels do this.
- **As dense arrays over one block's points** (`dense_block`, through
  `sum_dense_ao_blocks`), screened-out AOs zero, with that block's AO Hessian
  when asked. This serves per-point code written for dense arrays (the DH
  XC-II term) unchanged, in O(block × nbasis) memory.

`sum_dense_ao_blocks` runs the blocks in parallel into per-block partials,
added in block order, so the result is the same at any thread count.
`to_dense` (the whole grid) and `as_blocks` (dense arrays as blocks with every
AO kept) remain only for tests.

## What changed

- **The f_xc kernels** (`prepare_rks_xc_kernel`, `prepare_uks_xc_kernel`,
  `src/dft/analytic_hessian.cpp`) hold the screened grid by `shared_ptr`
  (`PreparedSystem::ao_blocks_shared()`) instead of copying four dense
  npts × nb arrays into their snapshot. `apply_batch` works per block on the
  kept AOs; a block that keeps every AO adds its product in place, as before.
  This one change moved all seven callers: SOSCF, stability, polarizability,
  TDDFT, the analytic KS Hessian and both DH responses. A dense overload
  (through `as_blocks`) remains for tests.
- **The DH XC-II term**, RKS (`build_dh_eq33_xc_*`, `dh_pt2_gradient.cpp`)
  and UKS (`build_udh_*_complete_xc_ii_gradient`), runs through
  `sum_dense_ao_blocks`. Each block builds its own AO Hessian and its own
  φP and ∇φP products, which were also whole-grid npts × nb arrays. The
  per-point arithmetic is unchanged. Its inputs no longer take an AO Hessian.
- `PreparedSystem::dense_ao()` and its cache are deleted.

## Measurements

C1 H2O2, Cartesian cc-pVDZ (40 AOs), `grid fine` (133,036 points), 4
threads, Apple M-series:

| Run | Wall | Peak RSS |
|---|---:|---:|
| B2PLYP gradient, before | 89–94 s | 805–1103 MB (4 runs) |
| B2PLYP gradient, after | 89–92 s | 402 MB (3 runs, all equal) |
| B3LYP gradient (no dense consumer), before / after | 6.7 / 6.3 s | 375–386 / 385 MB |

The DH gradient now peaks at the B3LYP floor. Before, its peak moved by
300 MB between identical runs, depending on when the large arrays
overlapped. The arrays removed, at npts × nb × 8 B = 42.6 MB each: the dense
set (4), the kernel's copy (4), the whole-grid AO Hessian (6) and the XC-II
products (up to 4 per call).

## Gates

- `planck-dft-xc-gradient-threads`: on a separated dimer screened at 1e-4
  (most blocks drop the far monomer's AOs), the screened f_xc kernel equals
  the dense one over the same AOs to ≤ 1.4e-14 relative (RKS and UKS, LDA,
  GGA and a UKS meta-GGA), bitwise at 1, 2, 3, 4 and 8 threads. A scatter
  that drops each block's last kept AO fails it. The DH XC-II thread-identity
  check runs on the block sum.
- The DH and UDH unit tests, the analytic-Hessian kernel tests and
  `planck-dft-coulomb-response` pass with their XC-II and kernel inputs as
  blocks.
- B2PLYP and B3LYP gradients above equal the old binary to every printed
  digit; the core and extended regression suites pass.

## Not done

- Spatial point sorting and shell prescreening by extent (22 % fewer AO
  entries on water12): they change the order of every grid sum, so they need
  their own determinism gate. `docs/DFT_DEFAULT_GRID_SCOPE.md`.
- The DH XC-II blocks are dense over their points: they skip no screened-out
  AO in their arithmetic, only in memory. Running them on the kept AOs would
  cut their work on extended systems; it is a speed change, not a memory one.
