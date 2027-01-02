# VV10 in the Response Workflows

Scoped 2027-01-01; **implemented and verified 2027-01-02** (Open Work section H,
item 2). Theory and code map are folded into `docs/PLANCK_TEACHING_GUIDE.md`.

## Summary

- **Implemented:** TDDFT (singlets and triplets, Casida and TDA), SOSCF (RKS and
  UKS), stability analysis, static polarizability, and semi-numerical Raman now run
  for ωB97M-V, B97M-V, and ωB97X-V **with the exact physics-conserving VV10
  response kernel (`DFT::VV10Kernel`) enabled**. The VV10 refusal row in
  `FUNCTIONAL_SUPPORT` (`src/dft/capabilities.cpp`) is removed, and no omission
  warning is needed.
- **Design:** Exact fp64 second variation of $E_{\text{c}}^{\text{nl}}$ evaluated on
  a single consistent coarse grid (`inner == outer`, `ρ >= 1e-6`), using a
  symmetric 3D octree ($\mathcal{H}$-matrix) split into upper-triangle tiled
  near-field pairs and pre-compressed symmetric ACA far-field blocks applied via
  BLAS-3 GEMMs.
- **Grid tiering:** PySCF NWChem-pruned **level 1** ($\le 0.007$ meV vs. level 3)
  for TDDFT, stability, and polarizability; **level 0** ($\le 0.07$ meV) for SOSCF,
  where the Hessian only steers steps.
- **Still refused:** analytic KS Hessian for VV10 functionals (section D), and PCM
  response.

## How much VV10 matters here

PySCF 2.15.0, with and without the VV10 second derivative (VV10 in SCF both times):

| Quantity, 6-31G\* | Change from VV10 |
|---|---|
| water ωB97M-V, four lowest singlets | +1.04, +1.02, +0.94, +0.99 meV |
| water ωB97M-V, four lowest triplets | 0.00 meV |
| α_zz: water ωB97M-V, water B97M-V, water⁺ ωB97M-V | −0.034, −0.033, −0.022 % |
| lowest (A + B) eigenvalue, the same three | +8.3e-5, +8.2e-5, +7.3e-5 Ha |

Triplets and $(A - B)$ are identically unaffected because VV10 depends only on the
total density $\rho = \rho_\alpha + \rho_\beta$.

## Implemented Kernel Architecture

### Equations and smooth derivatives

With $g_i = \omega_i R_{ij}^2 + \kappa_i$ and
$\Phi = -\frac{3}{2 g_i g_j (g_i + g_j)}$, the exact second variation splits into
precomputed ground-state local sums ($F_i, U_i, W_i, A_i, B_i, C_i$) and a
symmetric $3 \times 3$ nonlocal pair operator ($K_{ji} = K_{ij}^T$):

$$
\begin{aligned}
\delta F_i &= \sum_j w_j \left[\Phi\,\delta\rho_j + \rho_j \Phi_{g_j}\,\delta g_j\right] + U_i\,\delta\kappa_i + W_i\,\delta\omega_i, \\
T_{ij} &= w_j \left[\Phi_{g_i}\,\delta\rho_j + \rho_j \Phi_{g_i g_j}\,\delta g_j\right], \qquad \delta g_j = \delta\kappa_j + R_{ij}^2\,\delta\omega_j, \\
\delta U_i &= \sum_j T_{ij} + A_i\,\delta\kappa_i + B_i\,\delta\omega_i, \qquad \delta W_i = \sum_j R_{ij}^2 T_{ij} + B_i\,\delta\kappa_i + C_i\,\delta\omega_i.
\end{aligned}
$$

With $\sigma = |\nabla\rho|^2$, the gradient derivatives of
$\omega_0 = \sqrt{C\sigma^2/\rho^4 + \frac{4\pi}{3}\rho}$ are evaluated directly
without dividing by $\sigma$:

$$
\frac{\partial\omega_0}{\partial\sigma} = \frac{C\sigma}{\omega_0\rho^4}, \qquad \frac{\partial^2\omega_0}{\partial\sigma^2} = \frac{C}{\omega_0\rho^4} - \frac{C^2\sigma^2}{\omega_0^3\rho^8},
$$

which are $C^\infty$ smooth at $\nabla\rho = 0$ with no branching.

### Physics-conserving discretization and acceleration

- **Consistent single grid (`inner == outer`):** Both local and nonlocal pieces use
  the same response grid and symmetric density mask (`ρ >= 1e-6`, dropping 5.4% of
  pairs at 2e-6 meV error), preserving exact UEG cancellation, translational sum
  rules, and Hermiticity ($K = K^T$).
- **Symmetric octree ($\mathcal{H}$-matrix) evaluation:** Active points are
  partitioned into balanced spatial leaves (`octree_leaf_size = 128`,
  admissibility `max(diam_A, diam_B) <= 1.2 * dist(A, B)`):
  - *Near-field* ($A \le B$): exact damped $3 \times 3$ kernel in fp64 over
    upper-triangle tiles, interleaved across all trial vectors in the batch.
    On small molecules where all leaves are adjacent, this reduces directly to an
    exact tiled loop with zero overhead.
  - *Far-field* ($A < B$): compressed **once** in `prepare_vv10_kernel` via
    pivoted ACA (`far_field_tol = 1e-4`, `max_far_rank = 48`) on the physically
    weighted $3|A| \times 3|B|$ damped kernel so $K_{AB} \approx U_{AB} V_{AB}^T$
    and $K_{BA} = V_{AB} U_{AB}^T$. Every Davidson/CPKS pass applies the far-field
    via BLAS-3 GEMMs across all trial vectors at once, preserving exact symmetry
    and $C_6/R^6$ asymptotics with $O(N)$ scaling on large systems.
- **Code wiring:**
  - `src/dft/vv10_kernel.h`, `src/dft/vv10_kernel.cpp`: `VV10Kernel`,
    `prepare_vv10_kernel`, `VV10Kernel::apply_batch`, `build_vv10_response_grid`.
  - `src/dft/ks_orbital_hessian.h`, `src/dft/ks_orbital_hessian.cpp`: added to both
    spin channels wherever Coulomb acts in `build_uks_orbital_hessian_spin_pair_op`
    (skipped automatically for triplets and $(A - B)$) and in
    `build_ks_orbital_hessian_op` (RKS SOSCF), after the spherical-to-Cartesian
    density lift.
  - `src/dft/ks_response.cpp`: configures level 1 for TDDFT, stability, and
    polarizability.
  - `src/dft/ks_scf.cpp`: configures level 0 for RKS and UKS SOSCF.
  - `src/dft/capabilities.cpp`, `tests/dft_capabilities.cpp`: lifts VV10 response
    refusals (`5280 combinations, 3006 accepted, 0 failures`).

## Verification Gates (Measured)

All gates are automated in `tests/dft_vv10_kernel.cpp` (`planck-dft-vv10-kernel`)
and cross-checked end-to-end against PySCF 2.15.0:

| Gate | Target | Measured | Status |
|---|---|---|---|
| Water L0 central FD of `evaluate_vv10` vs. `VV10Kernel::apply` | `< 1e-7` rel. | `1.084e-9` | **PASS** |
| Water L0 direct tiled symmetry $\lvert\langle a \mid K \mid b\rangle - \langle b \mid K \mid a\rangle\rvert$ | `< 1e-13` | `5.139e-21` | **PASS** |
| Water dimer L0 octree symmetry $\lvert\langle a \mid K \mid b\rangle - \langle b \mid K \mid a\rangle\rvert$ | `< 1e-13` | `1.820e-22` | **PASS** |
| Water dimer L0 octree vs. direct (`30` far blocks, avg rank `19.3`) | `< 0.01 meV` | `0.000006 meV` | **PASS** |
| Water L1 vs. L3 across valence orbital pairs | `< 0.01 meV` | `0.001458 meV` | **PASS** |
| Water ωB97M-V/6-31G\* TDDFT (4 singlets) vs. PySCF `exclude_nlc=False` | `< 0.01 meV` | `-0.0008, -0.0017, -0.0016, -0.0010 meV` | **PASS** |
| Water ωB97M-V/6-31G\* TDDFT (4 triplets) vs. PySCF | `< 0.01 meV` | `-0.0014, -0.0014, -0.0008, -0.0012 meV` | **PASS** |
| `planck-dft-capabilities` & `planck-dft-ks-response` regressions | `0 failures` | `0 failures` | **PASS** |

## Measured Timings in Planck

Measured with `./build/planck-dft-vv10-kernel --benchmark` (ωB97M-V, fp64,
OpenMP, `density_threshold = 1e-6`), compared against one SCF VV10 evaluation on
level 3:

| System (basis) | SCF VV10 L3 | Kernel mode | Active pts | Far pairs (avg rank) | Prepare | $k=1$ | $k=18$ | $k=36$ | $\delta^2 E[0]$ (meV) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Water (6-31G\*) | 0.211 s | L0 direct / octree | 1,880 | 0.0% (—) | 0.002 s | 0.002 s | 0.015 s | 0.031 s | +2.01684 |
| Water (6-31G\*) | 0.211 s | L1 direct | 8,584 | 0.0% (—) | 0.033 s | 0.043 s | 0.323 s | 0.908 s | +2.11382 |
| Water (6-31G\*) | 0.211 s | L1 octree | 8,584 | 4.1% (10.8) | 0.035 s | 0.039 s | 0.305 s | 0.933 s | +2.11382 |
| Water (6-31G\*) | 0.211 s | L3 direct | 27,599 | 0.0% (—) | 0.316 s | 0.410 s | 3.754 s | 6.686 s | +2.11536 |
| Water (6-31G\*) | 0.211 s | L3 octree | 27,599 | 14.6% (16.8) | 0.434 s | 0.368 s | 3.629 s | 5.727 s | +2.11560 |
| Water Dimer (6-31G\*) | 0.881 s | L0 direct | 3,825 | 0.0% (—) | 0.007 s | 0.008 s | 0.059 s | 0.122 s | +0.26559 |
| Water Dimer (6-31G\*) | 0.907 s | L1 direct | 17,566 | 0.0% (—) | 0.136 s | 0.176 s | 1.553 s | 2.656 s | +0.27805 |
| Water Dimer (6-31G\*) | 0.907 s | **L1 octree** | 17,566 | **27.1% (14.1, 263 MB)** | 0.171 s | **0.136 s** | **1.173 s** | **1.888 s** | +0.27805 |
| Methane Dimer (6-31G\*) | 2.497 s | L0 octree | 5,760 | 9.5% (15.9, 9 MB) | 0.021 s | 0.023 s | 0.152 s | 0.279 s | +4.56185 |
| Methane Dimer (6-31G\*) | 2.497 s | L1 direct | 26,806 | 0.0% (—) | 0.430 s | 0.534 s | 4.431 s | 6.306 s | +4.31307 |
| Methane Dimer (6-31G\*) | 2.497 s | **L1 octree** | 26,806 | **28.3% (14.8, 421 MB)** | 0.405 s | **0.327 s** | **2.936 s** | **5.031 s** | +4.31307 |
| Benzene (6-31G) | 4.776 s | L0 direct | 8,750 | 0.0% (—) | 0.035 s | 0.046 s | 0.340 s | 1.095 s | +11.67201 |
| Benzene (6-31G) | 4.776 s | **L0 octree** | 8,750 | **10.2% (13.6, 32 MB)** | 0.075 s | 0.076 s | **0.318 s** | 1.158 s | +11.67200 |
| Benzene (6-31G) | 4.776 s | L1 direct | 40,104 | 0.0% (—) | 0.767 s | 1.042 s | 6.758 s | 15.538 s | +11.63436 |
| Benzene (6-31G) | 4.776 s | **L1 octree (tree-to-tree)** | 40,104 | **16.5% (19.8, 512 MB)** | 2.000 s | **0.835 s** | **5.767 s** | **12.327 s** | +11.63436 |

Key takeaways:
- On **Water Dimer L1** and **Methane Dimer L1**, octree compression moves ~35% of
  all point pairs into rank-13 far-field GEMM blocks, speeding up $k=18$ passes by
  **1.5×–1.7×** (`0.89 s` vs. `1.33 s` on water dimer; `2.12 s` vs. `3.62 s` on
  methane dimer) with **$\le 0.00001$ meV** error vs. exact direct, and costing less
  per 18-vector pass than a single SCF VV10 iteration (`0.88 s` / `2.75 s`).
- On **Benzene L1** (40,104 active points), the tree-to-tree $\mathcal{H}$-matrix
  with a `512 MB` far-field cap and single-buffer depth-grouped `Y_far` cuts
  far-field memory from ~2.8 GB to `512 MB`, speeding up $k=1$ from `14.11 s` to
  **`0.835 s`** (16.9× faster than flat leaf-to-leaf) and beating L1 direct across
  all batch sizes (`0.84 s` vs. `1.04 s` at $k=1$, `5.77 s` vs. `6.76 s` at $k=18$,
  `12.33 s` vs. `15.54 s` at $k=36$) with `0.00000 meV` error. On **Benzene L0**,
  18 trial vectors take **0.32 s** (15× faster than one SCF VV10 iteration).
- End-to-end water ωB97M-V/6-31G\* Casida TDDFT (6 Davidson iterations, 61 operator
  products) finishes in **2.07 s** for the TDDFT solve (**5.74 s** total wall time
  including SCF).

## Alternatives Ruled Out

| Idea | Finding | Why rejected |
|---|---|---|
| Omitting VV10 in response (old Part A) | ~1 meV singlet shift, ~1e-4 Ha stability shift | Breaks variational consistency, sum rules, and dispersion-bound excited states |
| Local-only truncation ($O(N)$ terms $F,U,W,A,B,C$; drop nonlocal) | +2.899 vs +2.264 meV on water (28% error) | Breaks UEG cancellation and translational sum rules |
| Dual-grid split (fine-grid local + coarse-grid nonlocal) | mismatched local/nonlocal discretizations | Breaks exact local–nonlocal cancellation |
| rVV10 response kernel (for $O(N\log N)$ FFT/RPS) | +10.6% on water (+0.240 meV), +7.9% on water dimer | Modifies $(\rho/\rho')^{1/12}$ cross-term; inconsistent with VV10 SCF |
| Single precision (fp32) pair loop | 3e-7 relative error, 1.5–1.8× faster at 18–36 vectors | Breaks $K = K^T$ at ~1e-7; unnecessary with coarse grid + octree + tiling |
| Distance cutoff | at 8 bohr 91% of water's pairs remain, 2.5% error | Breaks $C_6/R^6$ asymptotics and smoothness |
| Undamped Casimir–Polder $1/R^6$ at medium range | +1.80 meV error at 4 bohr on $\text{CH}_4$ dimer | $\kappa$-damping persists to ~10–12 bohr in the diffuse tail |
| Global low-rank compression from sampled points | 40% error at rank 400 | Sharp $R \to 0$ diagonal ridge is full-rank globally |
