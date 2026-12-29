# Scope: what does it take to retire the dense AO-on-grid arrays?

Scoped 2026-12-29, from the RI-DH baseline (`docs/RI_DH_GRADIENT_SCOPE.md`):
the peak memory of a DH gradient is the AO grid, not the ERI tensor. This is
"AO screening stage 2" of `docs/DFT_DEFAULT_GRID_SCOPE.md` (Open Work §13),
which said "not needed unless a measurement asks for it". This is that
measurement. The scope expires when it lands; rewrite it then as the answer.

## Short answer

- **What exists.** `ScreenedAOGrid` (`src/dft/ao_grid.h`) stores AO values
  and gradients per 128-point block, keeping only the AOs above 1e-12 on that
  block. The KS SCF (density, XC matrix) and the KS XC nuclear gradient run on
  it through `AOBlockView`. The KS gradient and the analytic KS Hessian build
  the AO Hessian per block (`dft_gradient.cpp`, `analytic_hessian.cpp`),
  never on the whole grid.
- **What still goes dense.** `PreparedSystem::dense_ao()` rebuilds
  whole-grid `AOGridEvaluation` arrays from the blocks on first use: 4 arrays
  of npts × nb doubles. Two kinds of consumer take them:
  - **The f_xc kernels** (`prepare_rks_xc_kernel`, `prepare_uks_xc_kernel`,
    `src/dft/analytic_hessian.cpp`). They also *copy* the dense arrays into
    their snapshot (`RKSXCKernelData::ao`), so a kernel costs a second dense
    AO set. One kernel serves seven callers: SOSCF (`ks_scf.cpp`), stability
    and polarizability (`ks_response.cpp`, `ks_orbital_hessian.cpp`), TDDFT
    (`tddft.cpp`), the analytic KS Hessian (`ks_evaluator.cpp`) and both DH
    responses (`dh_pt2_gradient.cpp`, `udh_ks_response.cpp`).
  - **The DH XC-II term**, RKS (`DHEq33XCFixedDensityInputs`) and UKS
    (`UDHXCIIInputs`, `udh_driver.cpp`). It takes the dense arrays and a
    whole-grid AO Hessian (`evaluate_ao_hessian_on_grid` with no column
    list): 6 more npts × nb arrays.
- **The fix is one mechanism, not seven.** The f_xc kernels run on the
  screened blocks, sharing them instead of copying, as the XC matrix does.
  Then XC-II runs per block with a per-block AO Hessian, as the KS XC
  gradient does. After that `dense_ao()` and `to_dense` have no production
  caller and are deleted; tests that want dense arrays build them
  test-side.

## The measurement

C1 H2O2 B2PLYP gradient, Cartesian cc-pVDZ (40 AOs), `grid fine`
(133,036 points), 4 threads: 146 s, **967 MB** peak. The arrays, at
npts × nb × 8 B = 42.6 MB each:

| Object | Arrays | MB |
|---|---:|---:|
| `dense_ao()` values + gradients | 4 | 170 |
| the f_xc kernel's copy of them | 4 | 170 |
| whole-grid AO Hessian (XC-II, GGA) | 6 | 255 |
| `ScreenedAOGrid` (nearly every AO kept on so small a molecule) | ≤ 4 | ≤ 170 |

That is ~600 MB of grid arrays that a blocked code does not hold at once:
the dense set, its copy and the Hessian. On a larger molecule the screened
set shrinks (water12: 27 % of entries kept), while the dense ones grow as
npts × nb, so the share grows with size.

Still to measure (step 0): the peak of a B3LYP gradient on the same input,
which has no dense consumer, and of the DH gradient after each step.

## Steps, in order

### 0. Baseline

Peak RSS and wall time, same build, of: the DH gradient above; a B3LYP
gradient on the same input (the screened-only floor); KS SOSCF and TDDFT on
water / cc-pVDZ. Re-run after each step.

### 1. The f_xc kernels on screened blocks

`prepare_rks_xc_kernel` and `prepare_uks_xc_kernel` take the
`ScreenedAOGrid` and hold it by shared ownership, not by copy (the grid
outlives every kernel at one geometry; `PreparedSystem` would own it through
a `shared_ptr`). `apply` and `apply_batch` loop over `AOBlockView`s,
gathering and scattering the trial density on each block's kept AOs, as
`assemble_xc_matrix` does, in the same fixed bins, so the result is
thread-count invariant.

- One change moves all seven callers.
- Gates: `apply` on screened vs dense blocks to ≤ 1e-15 relative on a
  separated dimer (where screening drops columns), bitwise at 1–8 threads
  (the `planck-dft-xc-gradient-threads` pattern), with a mutation that drops
  a kept column caught; then every SOSCF, stability, polarizability, TDDFT,
  analytic-Hessian and DH regression case unchanged to its printed digits.

### 2. DH XC-II per block

RKS and UKS XC-II read `AOBlockView`s and build the AO Hessian per block
(`evaluate_ao_hessian_on_grid(basis, block_grid, blk.cols)`), as
`compute_xc_nuclear_gradient_rks` does. First check whether XC-II can *be*
that function with the relaxed density as a second, contracted density.
XC-II is D_relaxed : dV_XC[P]/dx at a fixed grid, so it carries the f_xc
response of P to the AO motion that the KS gradient does not. If it cannot,
the two share the block loop and the per-block Hessian, not two copies of
them.

- Gates: the XC-II channels equal to the dense ones to ≤ 1e-14, RKS and UKS,
  LDA and GGA (extend `planck-udh-xc-ii-lda` / `-gga` and the RKS XC-II test
  with a screened-vs-dense comparison); the DH FD gates of
  `docs/DH_IMPLEMENTATION.md` §8.

### 3. Delete the dense path

Port what is left (the DH Eq. 41 XC inputs, the analytic Hessian's `ao`
argument, TDDFT's kernel call), then delete `PreparedSystem::ao_dense`,
`dense_ao()` and `to_dense`. A test that needs dense arrays builds them
from the blocks itself, as `tests/dh_dense_oracle.h` does for the DH
four-index objects, so no test allocation becomes a production requirement.

## Not in this scope

- Spatial point sorting and shell prescreening by extent (the rest of AO
  screening stage 2; 22 % fewer AO entries on water12). They shrink the
  screened set further, but they change the order of every grid sum, so
  they need their own determinism gate.
- The grid itself (points and weights) and the VV10 grid.
- Meta-GGA AO second derivatives for τ in the response: they follow the same
  per-block rule when meta-GGA analytic Hessians arrive (Open Work §4).
