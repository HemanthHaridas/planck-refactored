---
name: Integral Engine
description: Obara-Saika, Rys, and HGP ERI engines, shell pairs, dispatch
type: implementation
priority: high
include_in_claude: true
tags: [integrals, obara-saika, rys, hgp, eri, shell-pairs]
---

# Integral Engine

## Overview

Three ERI engines, selected via `IntegralMethod`:
- `ObaraSaika` — Obara-Saika horizontal/vertical recurrences
- `RysQuadrature` — Rys quadrature (alternative)
- `HeadGordonPople` — HGP variant with VRR built once per primitive pair and
  HRR hoisted to the contracted shell-quartet level (`hgp` / `head-gordon-pople`
  in input)
- `Auto` — dispatch based on angular momenta (picks faster engine per shell quartet)

## Shell Pairs

`src/integrals/shellpair.cpp` + `shellpair.h`

`ShellPair` stores:
- Gaussian product center P = (α_a * A + α_b * B) / (α_a + α_b)
- Prefactor K_ab = exp(-α_a * α_b / (α_a + α_b) * |A-B|²)
- Sum of exponents ζ = α_a + α_b
- References to shell A and shell B

`build_shellpairs` ordering: **row-major** with outer loop over ia, inner loop over ib ≥ ia (upper triangle). This is an important invariant — see [[Shell Pair Indexing]].

## Norm Factors

Contracted Gaussian norm Nc is folded into `Shell._coefficients` during GBS reading:
```
shell._coefficients *= Nc
```
No separate Nc factor needed anywhere in the integral code. See [[Norm Factors]].

## Obara-Saika Engine (`src/integrals/os.cpp`)

Standard OS scheme:
1. Compute primitive integrals via vertical recurrences (VRR)
2. Transfer angular momentum via horizontal recurrences (HRR)
3. Contract over primitives
4. Place result into AO matrix at positions given by `ContractedView._index`

OpenMP parallelized over shell-pair loops when `USE_OPENMP` is defined.

## HGP Engine (`src/integrals/hgp.cpp`)

The HGP engine implements the Head-Gordon-Pople rearrangement of the OS
recurrences: VRR runs per primitive pair to build the `(a0|c0; m)` block,
those blocks are contracted across primitives into a single `(a0|c0)`
accumulator, and the two HRR passes (CD then AB transfer) run **once per
contracted shell quartet** instead of once per primitive pair. Same final
ERI value as OS — the savings come from amortizing HRR over the primitive
loop. Thread-local scratch (`g_hgp_scratch`) is resized per quartet and
reused.

Public entry points mirror OS one-for-one:

- `_compute_2e` (full ERI tensor) and `_compute_2e_fock` / `_fock_uhf`
  (direct SCF builds)
- `_contracted_eri_elem` (single contracted quartet, used by Fock builders
  and the gradient lowering term)
- `_compute_eri_deriv_elem` (12-component derivative, used by the gradient
  dispatcher)
- `_build_skeleton_eri_symm` and `_compute_2e_fock_{symm,symm_spherical}` in
  `src/symmetry/hgp_symm.cpp` — full-point-group direct SCF, same Cartesian-
  skin pattern OS and Rys use

### Screened kernels (LongRange / ShortRange)

HGP serves screened kernels natively across every public entry — per-quartet
`_contracted_eri_elem`, derivative `_compute_eri_deriv_elem`, full-tensor
`_compute_2e`, and direct-SCF Fock builds `_compute_2e_fock` /
`_compute_2e_fock_uhf`. No OS detour anywhere. The earlier Fock-side
fallbacks that delegated screened kernels to OS were lifted once the
per-quartet sweep + end-to-end SCF-energy comparator validated the native
path; see the regression IDs `water_{rhf,hse06,uhf_triplet,uks_hse06,
hse06_symm}_scf_energy_engine_os_vs_hgp`.

The screened scaling is applied inside `hgp_vrr`:

- Boys-argument scale `T = boys_scale · rho · |P-Q|²`
- WP/WQ vectors scaled by `wpwq_scale = screen.rho / rho`
- Prefactor scaled by `screen.prefactor_scale`
- C-VRR bra/ket coupling term `inv_2_delta` scaled by `boys_scale` for
  non-Coulomb kernels — see [[HGP Screened inv_2_delta]] for the bug this
  fixed

### Dispatcher

- SCF Fock builds dispatch through `src/integrals/base.h`:
  `engine == HeadGordonPople` routes to the HGP entries.
- Full-symmetry direct SCF dispatches through `src/scf/scf.cpp`
  (`full_symmetry_build_skeleton`, persisted when `nbasis_cart ≤ threshold`;
  above that, the fused direct build with signed-operation symmetry).
- Analytic gradient dispatches through the shared two-electron gradient loop
  in `src/gradient/two_electron_gradient.h`, which uses the shell-quartet block
  derivative chain (`auto_deriv_block_eri.h`) for `Auto` and
  `HartreeFock::Gradient::compute_eri_deriv_dispatch` (`src/gradient/gradient.{h,cpp}`)
  for per-component HGP/OS evaluation — engine-agnostic for all kernels
  (Coulomb, LongRange, ShortRange).
- MP2 / UMP2 analytic gradient (`src/post_hf/mp2_gradient.cpp`) routes its
  two-electron derivative contraction through `src/gradient/two_electron_gradient.h`
  (and `compute_eri_deriv_dispatch`), so the MP2/UMP2 gradient intermediates
  honor the selected engine (Auto block chain, HGP, or OS) rather than always
  using OS. Cross-engine equality is gated by
  `water_rmp2_gradient_engine_os_vs_hgp` (OS↔HGP RMP2 gradient identical to the
  8-decimal print precision); the UMP2 radical-cation input shares the same
  routing and matches to `0.000e+00` when compared manually.

### Test hooks retained for historical gates

`_contracted_eri_elem_native_test` and `_compute_eri_deriv_elem_native_test`
are now thin aliases of the production entries. They predate the screened-
guard lift, when the test hooks were the only way to exercise the native
path. Kept so existing test code links unchanged.

## ECP Integrals (`src/integrals/ecp.cpp`)

Effective core potentials (def2, Rb onward) come from libecpint.
`HartreeFock::ECP::_compute_ecp(basis)` returns the Cartesian U matrix over
`Basis::_ecps`; `_compute_potential` in `base.h` returns V_ne + U and is the
call every H_core build uses (HF driver, `rebuild_basis_dependent_state`, DFT
driver, counterpoise, SAD atoms). Never call `_compute_nuclear_attraction`
directly for H_core, or ECP atoms lose their core operator.

- V_ne uses `nuclear_charge()` = Z − n_core on ECP atoms.
- libecpint takes Gaussian94 `n` (power n − 2) and treats the largest-l channel
  as local, so U_L is added at l = L.
- Coefficients go in as `(c_p · Nc) · N_p`; `_component_norm` is applied per
  element afterwards. Cartesian order matches Planck's.
- libecpint's generator printed kernel constants at 6 digits (157.914 for
  16π²), a constant 2.09e-6 error on every off-centre type-2 integral;
  fixed by upstream PR #81 (with six further type-2/quadrature defects that
  broke derivatives past def2-TZVP). Planck pins upstream v1.1.0
  (`d7966f19`), which carries it.
- **One shared `ECPIntegral`.** From upstream #78 until v1.1.0 its `const`
  compute methods wrote shared scratch, so a shared engine raced (garbage
  integrals at 4 threads) and Planck built one per thread. v1.1.0 keeps the
  scratch in per-thread caches (robashaw/libecpint#82, closed), so
  `_compute_ecp` and `_compute_ecp_gradient` share one engine again.
- `describe_ecps` checks basis L and ECP L against `LIBECPINT_MAX_L` (8 since v1.1.0);
  libecpint only asserts it, and asserts are off in Release.

PySCF-gated to ≤1.1e-9 Eh on HI, AgCl, PdCO, AuH·H2O
(`tests/pyscf/def2_ecp_references.py`). Scope: `docs/DEF2_ECP.md`.

## Index Placement

After computing a block of ERIs for shell quartet (μν|λσ), the result is placed at:
- Row: `sp_mn.A._index` to `sp_mn.A._index + n_a - 1`
- Col: `sp_mn.B._index` to `sp_mn.B._index + n_b - 1`

This requires `ContractedView._index` to be correctly set. **Never use `invert_pair_index`** to recover (ii, jj) — use `sp.A._index` / `sp.B._index` directly.

## Parallelization and Load Balance

### Flattened triangular `_compute_2e` loop

The one-shot full-tensor `_compute_2e` in all four engines (`ObaraSaika`,
`HeadGordonPople`, `RysQuad::_compute_2e`, and `RysQuad::_compute_2e_auto`)
iterates the upper triangle of shell-pair quartets `q >= p`. Parallelizing
`#pragma omp parallel for` over `p` alone is badly load-imbalanced: thread 0
gets a full triangle row (`npairs` quartets) while the last thread gets one, so
the long rows starve the others at the barrier — this was the dominant idle in
the conventional-SCF / MP2 / post-HF ERI build.

Each engine now flattens the triangle into a single linear index
`t ∈ [0, npairs(npairs+1)/2)` and distributes **that** with
`schedule(dynamic, 64)`. `(p,q)` is recovered from `t` by closed-form inversion
of the row-major triangle (row `p` starts at `p*npairs - p(p-1)/2`), with
`while`-guards that absorb `sqrt` drift (verified exact through the real
8515-pair case). This `t → (p,q)` map is used **only** to assign work to threads
— AO placement still uses `sp.A._index` / `sp.B._index`, so the
"never `invert_pair_index` for placement" rule above is intact.

The output is bitwise-identical to the serial-row form because the scatter
(`write_eri_permutations`) is **store-only** (`#pragma omp atomic write`, every
writer storing the same canonical value), so the tensor is independent of the
order in which `(p,q)` pairs are visited. Gated by `planck-compute-2e` (golden
checksum + 8-fold permutational symmetry + Rys/Auto-vs-OS cross-check) and
`planck-hgp-engine-smoke` (OS↔HGP to 1e-12).

### Fused block Fock loop (`_compute_2e_fock{,_uhf,_batch}`)

Direct SCF Fock builds (`_compute_2e_fock`, `_compute_2e_fock_uhf`, and
batched multi-channel `_compute_2e_fock_batch` in `src/integrals/base.h`)
route through the shared memory-direct fused loop in
`src/integrals/fused_fock.h` (no `nb⁴` tensor allocated). Under `Auto`,
`src/integrals/auto_block_eri.h` chains closed forms (`low_l_eri.h`, total L ≤ 3),
the 2D Rys block kernel (`rys_block_eri.h`), and the HGP block kernel
(`hgp_block_eri.h`) per shell-quartet class; OS, HGP, and Rys share the same
loop and `fock_accumulate.h` accumulation modes (including `FockChannel`
batching and `quartet_orbit.h` symmetry-orbit handling). Partial Fock matrices
are binned by bra shell pair and summed in fixed bin order (and fixed rank
order under MPI), making the result bitwise identical at any thread or rank
count. Direct SCF builds incrementally (`G_prev + G[ΔP]`) with density-weighted
block screening that switches off below DIIS error 1e-8.

### Parallel 4-index transforms

The two dense 4-index transforms were serial hotspots that stalled every other
thread:
- `Correlation::transform_eri` (`src/post_hf/integrals.cpp`) — AO→MO transform
  used by MP2, CC, CASSCF, stability, and hybrid-DFT exchange.
- `BasisFunctions::transform_eri_cart_to_sph` (`src/basis/spherical.cpp`) — the
  whole-system `n_cart⁴` Cartesian→spherical transform run once per conventional
  spherical SCF.

Both are now parallelized with `#pragma omp parallel for schedule(static)` over
the leading index of each quarter transform, which strides whole disjoint output
slabs (no shared writes, no reduction, inner accumulation order unchanged →
bitwise-identical). Neither is ever called from inside an OpenMP region, and the
project disables nesting by default, so there is no over-subscription risk.
Gated by `planck-transform-eri` and `planck-transform-eri-sph` (golden +
brute-force oracle, multi- and single-threaded).

## Key Files

- `src/integrals/os.{h,cpp}` — Obara-Saika ERI, 1e integrals (overlap, kinetic, nuclear attraction, external-charge/PCM, ESP), and 1e/2e derivatives
- `src/integrals/rys.{h,cpp}`, `rys_detail.h` — Rys quadrature ERI with per-quartet thread-local `RysScratch`
- `src/integrals/rys_roots.{h,cpp}` — Chebyshev-fit + asymptotic Rys roots and weights (`n ≤ 13`)
- `src/integrals/hgp.{h,cpp}` — HGP ERI (VRR-per-pair + HRR-outside), native Coulomb/LongRange/ShortRange
- `src/integrals/base.h` — engine-dispatch wrappers (`_compute_potential`, `_compute_2e`, `_compute_2e_fock{,_uhf,_batch}`)
- `src/integrals/fused_fock.h`, `fock_accumulate.h`, `quartet_orbit.h`, `quartet_layout.h` — shared memory-direct fused Fock loop, `FockChannel` accumulation, symmetry-orbit helpers, and shared quartet scratch layout
- `src/integrals/block_eri.h`, `low_l_eri.h`, `hgp_block_eri.h`, `rys_block_eri.h`, `auto_block_eri.h` — shell-quartet block ERI kernels and the `Auto` block-kernel chain
- `src/integrals/hgp_deriv_block_eri.h`, `rys_deriv_block_eri.h`, `auto_deriv_block_eri.h` — shell-quartet first-derivative block kernels (used by `src/gradient/two_electron_gradient.h`)
- `src/integrals/hgp_deriv2_block_eri.h` — shell-quartet second-derivative block kernel (used by `src/freq/analytic_hessian.cpp`)
- `src/integrals/screening.{h,cpp}` — Schwarz screening bounds
- `src/integrals/multipole.{h,cpp}` — dipole and quadrupole AO integrals and moments (`os_1d_moments`, `_compute_multipole_matrices`, `_compute_multipole_moments`)
- `src/integrals/ecp.{h,cpp}` — libecpint v1.1.0 ECP integrals and nuclear gradients
- `src/integrals/shellpair.{h,cpp}` — shell pair data and construction
- `src/post_hf/ri/ri_eri.{h,cpp}`, `ri_block.h` — RI 2c/3c integrals and derivatives (on HGP block kernels), metric factorization, and RI-JK/RI-MP2 builders
- `src/symmetry/{os,rys,hgp}_symm.cpp` — full-point-group skeleton + Fock for each engine; SCF dispatches through `src/scf/scf.cpp`
