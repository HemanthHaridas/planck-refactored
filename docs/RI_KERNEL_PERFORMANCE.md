# Can the RI 3c/2c kernels do what the 4-centre kernels do?

Opened and answered 2026-11-30. Status lives in `vault/Status/`. Scope: the
RI integral kernels in `src/post_hf/ri/ri_eri.cpp` (the 3-centre tensor
(μν|P), the metric (P|Q) and their nuclear derivatives) and the RI-JK
assembly around them, which every RI-JK and RI-MP2 energy, gradient,
geomopt and frequency runs, once per fit (range-separated functionals fit
two or three kernels, `docs/RI_JK_ROUTINE.md` step 18).

## Answer

**Yes, and the integrals are no longer the cost.** The RI 3c/2c integrals
and derivatives now run on the 4-centre HGP block kernels: one primitive
pass per shell block, HRR once per contracted block, four SIMD lanes,
attenuated (erf/erfc) kernels included. The serial linear algebra around
them is threaded, and every Cartesian↔spherical transform goes shell block
by shell block. Results are unchanged (energies ≤ 1.3e-10 Eh, gradients
≤ 2.2e-10 Ha/Bohr from before) and print identically at 1, 3 and 4 threads.

Benzene, `tests/benchmarks/ri/`, 4 threads, median of 3:

| Run | Before (K0) | Now | Speedup |
|---|---|---|---|
| RHF RI-JK energy, 6-31G\*, def2-universal-JKFIT | 1.86 s | 0.42 s | 4.4× |
| RHF RI-JK gradient | 7.79 s | 0.77 s | 10× |
| RHF RI-JK gradient, spherical | 1.13 s (after K1b) | 0.70 s | |
| RKS CAM-B3LYP RI-JK energy (1/r + erf fits) | 5.52 s | 4.12 s | 1.3× (the rest is the grid) |
| RKS CAM-B3LYP RI-JK gradient | 17.95 s | 5.47 s | 3.3× |
| RHF RI-JK energy, 16-water chain, spherical 6-31G\* | 25.8 s (after K3) | 17.6 s | |
| RHF RI-JK gradient, 16-water chain | 42.9 s (after K3) | 31.5 s | |
| RI-MP2 gradient, cc-pVDZ-RIFIT | 23.78 s | 18.72 s | 1.3× (the rest is the exact-integral HF terms) |
| RHF RI-JK energy, cc-pVTZ / cc-pVTZ-JKFIT, Cartesian | 16.5 s | 4.66 s | 3.5× |
| RHF RI-JK energy, cc-pVTZ, spherical | 7.08 s (after K1b) | 3.38 s | |

The gradient's own share (gradient run minus energy run) fell 14× for
RHF (5.9 → 0.41 s) and 6× for CAM-B3LYP (12.4 → 2.0 s).

**What the time is now.** On an extended system (16-water chain, spherical
6-31G\*, 17.6 s energy / 31.5 s gradient) the block kernels held 42
samples of a 40 s, 4-thread `sample` profile before K4. The cost is RI-K's
dense N⁴ work in the SCF (the `build_ri_k` GEMMs); the serial triangular
solves and the gradient's dense exchange contraction next to it went in K4.

## Where it stands

| Step | What | Status |
|---|---|---|
| K1 | 3c/2c integrals and derivatives on the HGP block kernels | **Done** |
| K1b | RI-JK Fock assembly threaded (unpack, RI-J, RI-K) | **Done** |
| K3 | Cartesian↔spherical transforms by shell block, both directions | **Done** |
| K4 | Metric solves threaded; low-rank exchange in the gradient | **Done** |
| K2 | Schwarz screening of the 3c blocks | **Deferred**: the kernels are 42 samples of a 40 s, 4-thread profile on the water chain, so screening them buys nothing measurable |
| — | RI-K exploiting B_Q sparsity on extended systems | Not started; the next lever, and a project of its own |

## How it works

**The 3-centre integral is a 4-centre one.** (ab|c) = (ab|c 1) with a unit s
function on the ket, and (P|Q) = (P 1|Q 1). The unit function is a primitive
of exponent 0 and coefficient 1 on the aux centre, so the (c, 1) pair has
ζ = γ, Q = C and prefactor (π/γ)^{3/2}, and the 4-centre seed
2π^{5/2}/(ζη√(ζ+η)) K_ab equals the 3-centre seed
(π/ζ)^{3/2} K_ab · 2π/γ · √(ζ/δ) exactly. No new recurrence:

- `HgpBlockKernel` gives (μν|P) and (P|Q).
- `HgpDerivBlockKernel` gives the derivatives from one VRR at
  (L_AB+1 | L_C+1) with accumulators weighted 1, 2α, 2β, 2γ; the unit leg's
  derivative is zero.
- `vrr_lanes` takes ω: λ = ω²/(ω²+ρ) scales T, WP, WQ, ρ/ζ, ρ/η and 1/2δ,
  and the seed by √λ, all in per-lane setup. erfc is the Coulomb pass minus
  the erf pass. The kernels take attenuated requests only with
  `allow_attenuated`, so the 4-centre fused loops are unchanged (ω = 0 is
  bitwise the old path).

`ri_block.h` (`block::Layout`) groups the orbital functions into shells,
builds one first-component `ShellPair` per orbital shell pair (higher L as A)
and one (aux, unit) pair per aux shell, and a norm-ratio table spanning
orbital and aux functions. The per-element code stays as the fallback for a
block the kernel declines (L_A+L_B+1 > 12) and as the unit tests' oracle.

**Threading without losing determinism.** Eigen's own threading is off
(`EIGEN_DONT_PARALLELIZE`), so every threaded step splits disjoint outputs
with a fixed partition:

- unpacking B_Q: one thread per Q, reading its contiguous column;
- RI-J: c = Bᵀw one Q per thread, j = Bc one row slab per thread;
- RI-K: K = Σ_Q (B_Q L)(B_Q R)ᵀ (low rank L = X s, R = X; dense L = D,
  R = I), the factors of a ~64 MB chunk of Q stacked side by side, then
  K += left·rightᵀ one row slab per thread, chunks in Q order;
- metric solves B = J L⁻ᵀ and X = B L⁻¹ (`apply_metric_to_rows`): fixed
  256-row chunks;
- transforms: one aux column or aux shell per thread.

**Transforms by shell block.** The AO map C = `_cart_to_sph` (renormalized
per geometry) and the aux map T are block-diagonal by shell.
`transform_packed_pairs` (AO legs; off-diagonal weights 1/1 for integrals,
½/2 for the gradient's pair-weighted density) and `transform_aux_columns`
(aux leg) apply them block by block, Cartesian→spherical for the integrals
and the metric, spherical→Cartesian for the gradient's lift.

**Low rank where a density appears.** `symmetric_low_rank` factors a
symmetric density as U s Uᵀ over its nonzero eigenvalues (rank n_occ for an
SCF density). RI-K uses it (B2, `docs/ERI_FOCK_BLAS_SCOPE.md`), and since K4
so does the gradient's Pσ X_Q Pσ: U s (Uᵀ X_Q U) s Uᵀ, 2 nb²·rank per aux
function instead of 2 nb³.

## Validation

- `planck-ri-3c-eri`: block integrals against PySCF, Coulomb, erf and erfc,
  ≤ 6e-13.
- `planck-ri-3c-derivative-fd`: block derivatives against FD of the block
  integrals, ≤ 1.1e-8 (the FD floor); the attenuated element derivatives
  ≤ 1e-9.
- All 65 `ri`-tagged regression cases after each step: the PySCF-pinned
  energies, gradients, stability and geomopt (Cartesian and spherical,
  range-separated included), the RI-MP2 FD gates and the MPI smoke runs.
- Benchmark outputs compared with K0 after each step; thread invariance
  checked at 1, 3 and 4 threads.

## The steps, with their evidence

### K0. Baseline

Build `adf6c5d5` plus `docs/RI_JK_ROUTINE.md` step 18.

| Run | Energy | Gradient | Gradient share | Peak RSS (gradient) |
|---|---|---|---|---|
| RHF RI-JK, 6-31G\*, def2-universal-JKFIT | 1.86 s | 7.79 s | 5.9 s | 252 MB |
| RKS CAM-B3LYP RI-JK | 5.52 s | 17.95 s | 12.4 s | 1481 MB |
| RI-MP2, 6-31G\*, cc-pVDZ-RIFIT | 9.61 s | 23.78 s | 14.2 s | 910 MB |
| RHF RI-JK, cc-pVTZ, cc-pVTZ-JKFIT | 16.5 s | — | — | 1024 MB |

`sample` on the RHF gradient run: of ~17k active samples,
`_3c_eri_primitive` 11.6k, the `memset` of its re-zeroed scratch 1.0k, Boys
0.9k, `malloc`/`free` of a per-call HRR vector ~1.4k, emulated TLS ~0.3k:
about 85 % of the run was the per-component 3c path, which ran a full VRR
and HRR for every Cartesian component of every AO function pair and aux
function (G6, `docs/GRADIENT_INTEGRAL_PERFORMANCE.md`, had threaded it but
left the kernel alone).

### K1. Shell-block integrals and derivatives

| Run | K0 | K1 |
|---|---|---|
| RHF RI-JK energy | 1.86 s | 1.23 s |
| RHF RI-JK gradient | 7.79 s | 1.64 s |
| RKS CAM-B3LYP RI-JK energy | 5.52 s | 4.98 s |
| RKS CAM-B3LYP RI-JK gradient | 17.95 s | 7.02 s |
| RI-MP2 gradient | 23.78 s | 20.85 s |
| RHF RI-JK cc-pVTZ energy | 16.5 s | 13.2 s |

### K1b. The serial RI-JK Fock assembly

After K1 the integrals left the profile. On the cc-pVTZ energy run, 33k of
~44k samples were threads idle at a barrier while three serial loops ran
every SCF iteration: `build_ri_3index_unpacked` (4.5k; it scattered each
packed row across all Q), `build_ri_j` (1.2k; row dots on a column-major
matrix) and the per-Q GEMM loop in `build_ri_k`.

| Run | K1 | K1b |
|---|---|---|
| RHF RI-JK energy | 1.23 s | 0.42 s |
| RHF RI-JK gradient | 1.64 s | 0.87 s |
| RKS CAM-B3LYP RI-JK energy | 4.98 s | 4.12 s |
| RKS CAM-B3LYP RI-JK gradient | 7.02 s | 5.72 s |
| RI-MP2 energy / gradient | 8.56 / 20.85 s | 8.21 / 18.72 s |
| RHF RI-JK cc-pVTZ energy | 13.2 s | 4.66 s |

### K3. Spherical transforms

The spherical cc-pVTZ energy took 7.08 s against 4.66 s Cartesian, with
fewer functions (264 against 300); 1.5k samples sat in the dense,
single-threaded C J Cᵀ per aux column (~2 n_cart³ flops each), with three
threads idle. The aux leg (M Tᵀ, T V Tᵀ) and the gradient's lift (Cᵀ G C per
aux column, wg T, Tᵀ γ T) were the same pattern. After: 3.38 s spherical
cc-pVTZ energy, 0.75 s spherical 6-31G\* gradient (from 1.13 s); outputs
identical to the last printed digit (only ±0 signs moved).

### K2. Screening, deferred

The plan was a Schwarz bound per block, |(μν|P)| ≤ Q_μν Q_P, plus a
contraction-weight bound in the derivative loops. Measured on the 16-water
chain (the extended case screening is for) after K3: the block kernels hold
42 samples in a 40 s, 4-thread `sample` profile. Reopen it only if a profile on a much larger or more
diffuse system shows the kernels again.

### K4. Metric solves and the gradient's exchange

The same water-chain profile: RI-K's GEMMs dominate (inherent N⁴ dense
work), then two serial triangular solves with three threads idle,
`fit_pair_factors` (B = J L⁻ᵀ, ~4.5k samples) and `x_pair_factors`
(X = B L⁻¹, ~4.9k), then the gradient's dense Pσ X_Q Pσ (~5k, 2 nb³ per aux
function). Changed: one `apply_metric_to_rows` for both solves, fixed row
chunks per thread; `symmetric_low_rank` shared by RI-K and the gradient.

| Run (single run) | K3 | K4 |
|---|---|---|
| 16-water chain energy | 25.8 s | 17.6 s |
| 16-water chain gradient | 42.9 s | 31.5 s |
| benzene RHF gradient | 0.87 s | 0.77 s |
| benzene RHF gradient, spherical | 0.75 s | 0.70 s |
| benzene CAM-B3LYP gradient | 5.72 s | 5.47 s |

The water-chain gradient prints as before (one ±0 sign moved); all 65 `ri`
cases pass; the benzene spherical RHF and CAM-B3LYP gradients print
identically at 1, 3 and 4 threads.

## Not in this doc

- RI-K that exploits B_Q sparsity on extended systems (local or sparse
  RI-K): the next lever after K4, its own scope.
- The 4-centre attenuated block kernels (C5): `allow_attenuated` makes them
  possible, but routing the fused Fock loop through them needs its own
  OS↔HGP gates.
- RI under MPI beyond what exists (`docs/RI_MPI_SCOPE.md`).
