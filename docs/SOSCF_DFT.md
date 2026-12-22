# DFT SOSCF (RKS and UKS)

Status lives in `vault/Status/Completion.md` and `vault/Status/Open Work.md`.

This file answers one architecture question:

**How does second-order SCF work for Kohn-Sham DFT — how is the orbital Hessian composed (analytic `f_xc` contraction), how is each term scaled, and how do hybrids, meta-GGAs, and UKS level shifting fit in?**

## Short answer

DFT SOSCF is the RHF/UHF pattern (`docs/SOSCF.md`, `docs/SOSCF_UHF.md`) with a KS-specific matrix-free orbital Hessian (`src/dft/ks_orbital_hessian.{h,cpp}`). Its `h_op` is composed inline from four linear-in-density pieces:

```
h_op(x) = diag_term ⊙ x  +  s · (J_packed + xc_packed + K_packed)
```

- `diag_term` — the orbital-energy-difference diagonal `ε(n_occ+a) - ε(i)`, virtual-major (`a·n_occ + i`). `DFT::orbital_energy_difference_diagonal`.
- `J_packed` — the Coulomb response. `J` is linear in the density, so `δJ(δP) = _compute_2e_j_direct(shell_pairs, δP, …)` (or the fitted RI-JK build under `scf_ri_jk`) — the same builder the KS loop uses every iteration, on the trial `δP`.
- `xc_packed` — the analytic XC second-derivative contribution (`docs/DFT_ANALYTIC_FXC_HESSIAN.md`), via `RKSXCKernel` (LDA/GGA RKS) or `UKSXCKernel` (UKS and τ-dependent meta-GGAs), then `pack_hessian_vector_product_cphf_order`.
- `K_packed` — **hybrids only**, the exact-exchange response. `K` is linear in the density exactly as `J` is, so this is just one more term of the same shape (see invariant 3).
- `s` — the kernel-vs-diagonal scale. **`s = 2` for RKS, `s = 1` for UKS** (invariant 2). The old code used `s = 1` for RKS too, which half-weighted the kernel and made the Newton *direction* slightly wrong; fixing it is what turned RKS PBE/LDA from linear to superlinear.

Everything else is reused: `solve_augmented_hessian`, `apply_orbital_rotation`, per-spin semicanonicalization, and the `scf_soscf_*` window logic. Off by default.

**Supported functionals:** LDA, GGA, τ-dependent **meta-GGAs** (pure, global hybrid, and range-separated hybrid; routed through the polarized `UKSXCKernel` with τ couplings in `src/dft/ks_orbital_hessian.cpp`), and all **global (B3LYP, PBE0) and range-separated (HSE06, CAM-B3LYP) hybrids**, for both RKS and UKS. **VV10** nonlocal-correlation functionals (ωB97M-V, B97M-V, ωB97X-V) are refused up-front by `validate_functional_support` in `src/dft/capabilities.cpp` because the response kernels have no VV10 second-derivative term. **PCM** and **SAO/symmetry** emit a one-time warning and fall back to plain DIIS; **UKS level shifting** defers SOSCF until the shift is released for unshifted physical-Fock polishing (invariant 5).

## Where the logic lives

- `src/dft/ks_scf.cpp` — `run_ks_scf`: the RKS SOSCF branch (`!unrestricted` loop) and the UKS SOSCF branch (unrestricted loop); `C_soscf_prev`/`eps_soscf_prev` (RKS) and `Ca_soscf_prev`/`Cb_soscf_prev`/`epsa_soscf_prev`/`epsb_soscf_prev` (UKS) persisted every iteration; `soscf_enabled` gates (including `active_level_shift == 0.0` in UKS); the one-time `[WRN] DFT SOSCF :` warning block; the step deadband (invariant 7)
- `src/dft/ks_evaluator.cpp` — `run_ks_scf_scaffold`, which invokes `run_ks_scf`
- `src/dft/ks_potential.cpp` — `assemble_current_ks_potential`, whose exact-exchange decomposition `h_op` mirrors
- `src/dft/uks_level_shift.{h,cpp}` — `build_uks_level_shift_matrix` and `validate_uks_unshifted_orbitals` for UKS virtual-space level shifting
- `src/dft/capabilities.cpp` — `validate_functional_support` / `FUNCTIONAL_SUPPORT`, refusing VV10 for SOSCF and other response workflows
- `src/dft/ks_orbital_hessian.{h,cpp}` — the orbital-Hessian operators both branches call: `build_ks_orbital_hessian_op` (RKS; routes meta-GGAs through `prepare_uks_xc_kernel`) and `build_uks_orbital_hessian_op` (UKS). The UKS one is also the operator `stability_check` diagonalizes in `planck-dft` (`analyze_uks_stability`, `docs/KS_STABILITY.md`), so a change to it moves both
- `src/dft/analytic_hessian.{h,cpp}` — `orbital_energy_difference_diagonal`, `RKSXCKernel` / `UKSXCKernel` (the XC kernel prepared once per operator), and `compute_analytic_xc_hessian_vector_product{,_polarized}` (`docs/DFT_ANALYTIC_FXC_HESSIAN.md`, including `drop_correlation_if_combined` — invariant 3a there)
- `src/dft/response_packing.{h,cpp}` — `pack_hessian_vector_product_cphf_order` (built on `HartreeFock::RotationBlock`)
- `src/dft/tddft.cpp` — `build_{closed_shell,unrestricted}_xc_kernel_blocks`, which now also use the analytic `f_xc` kernel (`prepare_uks_xc_kernel` / `UKSXCKernel::apply_batch`), no longer a finite difference of `V_xc`
- `src/integrals/base.h` — `_compute_2e_j_direct`, `_compute_2e_k_direct`, `_compute_2e_k_uhf_direct`, reused for `δJ` / `δK`
- `src/scf/aug_hessian.h` — `solve_augmented_hessian`, reused

## What invariants matter

### 1. The analytic `f_xc` kernel is used everywhere in production; no FD-kernel oracle remains in the runtime path

Decision D1 originally considered a finite-difference XC-kernel oracle first — cheap to reach, scoped explicitly as a small-system correctness reference, because as a SOSCF Hessian it costs `O(n_occ·n_virt)` full-grid XC evaluations per Newton step. The analytic `f_xc` path (`docs/DFT_ANALYTIC_FXC_HESSIAN.md`) was built and verified first, so DFT SOSCF wired it directly from the start. TDDFT (`src/dft/tddft.cpp`, `build_{closed_shell,unrestricted}_xc_kernel_blocks`) has since moved onto the same analytic `f_xc` (`prepare_uks_xc_kernel` / `UKSXCKernel::apply_batch`) as well, replacing the old central-difference `V_xc` kernel that broke on the discontinuous wPBEh (HSE) potential.

Design rule:

- Both DFT SOSCF and TDDFT use the analytic `f_xc` kernel (`RKSXCKernel` / `UKSXCKernel`). Point-level and total-energy finite-difference checks live in unit tests (`dft_gga_hessian_selfcheck`, `dft_analytic_hessian_polarized_production`), never as a runtime Hessian.

### 2. The kernel scales `s = 2` for RKS and `s = 1` for UKS — a curvature/kernel split, not a single constant

The exact Newton step is `−H_true⁻¹ g_true`. In the κ-parametrization `E(κ)` uses (rotation `κ_{ai}` in the α/β blocks), for the **closed-shell RKS** density (occupancy 2, so `dP/dκ = [R, P₀] = 2·dP` where `dP` is the `C_v·e·C_oᵀ + h.c.` convention `h_op` and `compute_analytic_xc_hessian_vector_product` build):

- **curvature term** `Tr(d²P/dκ²·F₀)` with `F₀` diagonal → `4·(ε_a − ε_i)` per unit direction. `h_op` supplies `diag_term ⊙ x`, so this wants `4×`.
- **kernel term** `Tr(dP/dκ · δV(dP/dκ))` — bilinear in `dP/dκ = 2·dP`, so `= 4·Tr(dP·δV(dP))`, and `pack(δV(dP))_{ai} = ⟨a|δV(dP)|i⟩` while `Tr(dP·δV(dP)) = 2·⟨a|δV(dP)|i⟩`. So the true kernel is `8·[J_packed + xc_packed + K_packed]_{ai}` — **`8×`, not `4×`**.
- `g_true = ∂E/∂κ_{ai} = Tr(dP/dκ·F₀) = 4·F_mo(a,i)`.

Divide `g_true` and `H_true` by 4: pair `g = F_mo` (unscaled) with `h_op(x) = diag ⊙ x + 2·(J + V_xc + K)`. That is `s = 2`.

**The old code used a bare `(J + V_xc)` — `s = 1`.** Magnitude was fine (the diagonal dominates), but the kernel correction to the Newton *direction* was half-weighted, which is why RKS water/6-31G/PBE converged *linearly* under SOSCF where it should be superlinear. Verified: on Slater/VWN5 (LDA — exact `δV_xc`) the composed `4·diag + 8·kernel` lands on a central FD of the true total energy to ratio `1.000000` at three directions as `h → 1e-4`, where the single `4×` misses by up to 1.8%.

**UKS is uniform `s = 1`.** The occupancy-1 per-spin density gives `dP^σ/dκ = 1·dP^σ`, so both the curvature term (`2·(ε_a − ε_i)`) and the kernel term (`2·Tr(dP^σ·δV(dP^σ))`) scale by the **same** factor 2 — `H_true = 2·H_bare` with `H_bare = diag + kernel` uniform, `g_true = 2·g_bare`. No RKS-style split.

Design rule:

- Verify the composed `h_op` against a finite difference of the **total** energy `E(κ)`, never `compute_analytic_xc_hessian_vector_product` alone against `E_xc(κ)` — the latter is missing the density-curvature term (`docs/DFT_ANALYTIC_FXC_HESSIAN.md`).
- RKS and UKS have different scale conventions — do NOT copy the RKS `2×` kernel factor into the UKS branch, and do not copy the UKS uniform scaling into RKS.
- LDA is the load-bearing check: `δV_xc` is exact there, so a ratio ≠ 1 isolates a scale error. GGA has a small FD-cancellation floor on small-magnitude directions (invariant 8).

### 3. A hybrid's K response is one more linear-in-density term, matching the KS build's decomposition

The KS potential build (`assemble_current_ks_potential` in `src/dft/ks_potential.cpp`) adds `-0.5 · (c_fr·K_Coulomb[P] + c_sr·K_ShortRange[P, ω])` to the RKS Fock and `-1.0 · (c_fr·K_C[Pσ] + c_sr·K_SR[Pσ, ω])` per spin to the UKS Fock. `K` is linear in the density, so `h_op` gains the same term on the trial `δP`, same coefficients, same sign, same prefactor:

- **RKS:** accumulate `c_fr·K_C[δP] + c_sr·K_SR[δP]` (both via `_compute_2e_k_direct`, `Coulomb` and `ShortRange` kernels, or fitted under RI-JK) into one `dK`, pack `-0.5·dK`.
- **UKS:** `_compute_2e_k_uhf_direct(shell_pairs, δPa, δPb, …)` once per kernel gives `(δKa, δKb)`; accumulate `c_fr·δKa + c_sr·δKa` into `dKa` (and `dKb`), pack `-1.0·dKa` into the α block, `-1.0·dKb` into the β block.

Global hybrids (B3LYP, PBE0): `c_sr == 0`. Pure short-range screened hybrids (HSE06): `c_fr == 0`. CAM-B3LYP: both nonzero — covered by the accumulation by construction.

Two prerequisites had to land first, each recorded elsewhere:

- **The RKS kernel scale** (invariant 2 above). A hybrid's K term rides the same `s = 2` as J and `V_xc`; before the scale fix it was half-weighted along with them.
- **The combined-XC `f_xc` double-count** (`docs/DFT_ANALYTIC_FXC_HESSIAN.md` invariant 3a). Every named hybrid (B3LYP, PBE0, HSE06) is a *combined* exchange-correlation libxc entry, so `compute_analytic_xc_hessian_vector_product{,_polarized}` was double-counting a correlation `f_xc` for them. Guarded now by `drop_correlation_if_combined`.

Together those two are the reason the B3LYP/PBE0 scale probe went from a 0.7–5.6% direction-dependent miss to ratio `1.000000`.

### 4. UKS packing matches `OrbitalHessian::uhf` — not a third convention

Two blocks in one vector via `HartreeFock::RotationBlock`: `[0, nova)` alpha, `[nova, nova+novb)` beta, virtual-major within each. `δJ` is one call on the **total** trial density `δP^α + δP^β` (matching the KS loop's own Coulomb build), then packed separately into the α and β `(a,i)` blocks; `δK` is spin-resolved (α from `δPa`, β from `δPb`) via `_compute_2e_k_uhf_direct`. Cayley rotation and semicanonicalization run per spin channel — one shared step vector, two `κ` matrices.

Design rule:

- Reuse the existing virtual-major CPHF convention (`HartreeFock::RotationBlock`, `pack_hessian_vector_product_cphf_order`, `Correlation::OrbitalHessian::uhf`) — the codebase already has two packings (that one and `ResponseExcitationSpace::flat_index`'s occupied-major); do not add a third.

### 5. UKS level shift is live and guarded in UKS SOSCF; semicanonicalization is kept

UKS implements virtual-space level shifting (`src/dft/uks_level_shift.{h,cpp}`, `build_uks_level_shift_matrix`, wired in `src/dft/ks_scf.cpp`). It shifts only the UKS iteration Fock matrices while keeping the physical Fock and energy untouched, then releases the shift (`active_level_shift = 0.0`) once the shifted phase stabilizes (`shift_release_tol`) to finish with unshifted physical-Fock polishing and validates the converged orbitals against the physical Fock (`validate_uks_unshifted_orbitals`).

Because the SOSCF gradient and Hessian are built against the physical unshifted Fock, UKS SOSCF explicitly guards on `active_level_shift == 0.0` (`src/dft/ks_scf.cpp`) and emits a one-time warning before the loop when `requested_level_shift > 0.0` noting that SOSCF is deferred until physical-Fock polishing. RKS does not apply `level_shift` in `src/dft/ks_scf.cpp`, so the RKS branch has no level-shift guard.

Semicanonicalization disabled over a 200-cycle pure-SOSCF window gave identical energies (RKS water/6-31G/PBE 126 vs 121 iterations, UKS triplet water/6-31G 27 vs 30), and is kept as cheap, pure gauge freedom.

Design rule:

- Never mix a level-shifted iteration Fock with the unshifted SOSCF orbital Hessian: gate SOSCF on `active_level_shift == 0.0` wherever level shifting is active (UHF and UKS). Keep semicanonicalization: pure gauge freedom, cheap.

### 6. A scope-cut gate needs a message, or the user's request is silently dropped

Runtime fallbacks (`soscf_enabled` in `src/dft/ks_scf.cpp`) exclude PCM, SAO/symmetry, and active UKS level shifting. A one-time `[WRN] DFT SOSCF :` line is emitted before the loop when SOSCF is requested (`scf_soscf_start` / `scf_soscf_diis_tol`) but disabled or deferred, naming the specific reason and confirming the calculation runs with plain DIIS rather than silently ignoring the keyword. Unsupported functional combinations that lack a response kernel (VV10) are hard-refused up-front in `src/dft/capabilities.cpp` (`validate_functional_support`).

Design rule:

- A runtime gate that disables a requested accelerator emits a warning naming the specific reason; a missing physics term in the response kernel (such as VV10) is refused up-front in `capabilities.cpp`.

### 7. Pure-SOSCF has a limit cycle at the density noise floor; a step deadband gives it a termination

With no DIIS handoff (`scf_soscf_cycles` large), the augmented-Hessian solve returns a nonzero rotation for any `g ≠ 0`, so the Cayley transform + Löwdin cleanup keeps perturbing the density by `~1e-10` forever. At `tol_density ≲ 1e-11` the run then hits `max_cycles` without converging — this is **pre-existing** (the RKS scale fix improved the limit-cycle floor ~15×, it did not create it) and **grid-independent** (identical at normal/fine/ultrafine).

The deadband: when `max|step| < tol_density`, hold the reference orbitals (`C_new = C_soscf_prev`, `eps_new = eps_soscf_prev`), so `next_density == density`, `RMS(D) = Max(D) = 0`, and `is_converged` can fire. The DIIS-handoff mode (default `scf_soscf_cycles = 3`) never reaches this — it hands back long before the step gets that small. Gated by `water_rks_pbe_soscf_puredeadband_631g`.

### 8. The gradient-shrinkage shape, and where it is genuinely limited

Post the RKS scale fix, RKS PBE and LDA converge **superlinearly** (each SOSCF step drops `|g|` ~50×), which the old `s = 1` code did not.

Two residual limits, both **pre-existing and unrelated to the K term**:

- **The polarized GGA `f_xc` for B88/LYP-based functionals** has a ~1e-4..1e-3 relative residual on small-magnitude directions in a whole-molecule FD probe. Verified this is **FD cancellation in the probe**, not an algebra error: the point-level FD of `δV_xc` for `gga_x_b88` / `gga_c_lyp` matches the analytic T1..T5 to ~1e-10, the same as PBE (`dft_gga_hessian_selfcheck` and its polarized twin cover PBE, B88, and LYP). A second difference of `E ~ O(75)` resolving `composed ~ O(1)` at `h = 1e-4` carries ~1e-3 relative noise; PBE0 (analytic PBE grid) lands on `1.000000`, B88/LYP grid sums scatter more.
- **Triplet-radical UKS landscapes are shallow.** SOSCF's Newton steps escape spurious stationary points DIIS gets stuck near and can land in a UKS basin ~1e-4 Eh **lower** than DIIS's. That is SOSCF working, but it means a UKS hybrid gate cannot assert "10-digit vs DIIS" on triplet water — it needs a clean single-minimum open-shell system (the water cation, `h2o_cation_uks_pbe0_soscf_631g`).

Design rule:

- DFT SOSCF's pass criterion is energy agreement with fully-converged DIIS first (on a system where DIIS *has* a unique minimum), gradient shape second. LDA is the exact reference; GGA carries a small FD floor on small directions.

## What was built

1. **`orbital_energy_difference_diagonal`** — the RKS/UKS orbital-gap diagonal via `RotationBlock::gaps`.
2. **The RKS `h_op` composition and SOSCF branch** (`src/dft/ks_orbital_hessian.cpp`, `src/dft/ks_scf.cpp`) — `diag_term`, Coulomb `δJ`, analytic XC (`RKSXCKernel`, or `UKSXCKernel` for meta-GGAs), hybrid `δK`, kernel-scaled `s = 2`, packed virtual-major; `solve_augmented_hessian`; `kSoscfMaxRot = 0.20`; `apply_orbital_rotation`; occ-occ/virt-virt semicanonicalization; the step deadband.
3. **The UKS SOSCF branch** — the polarized analogue, uniform `s = 1`. Per-spin persisted state, `[0,nova)+[nova,novb)` packing, `δJ` from the total trial density, spin-resolved `δK`, and `active_level_shift == 0.0` guard.
4. **The RKS kernel-scale fix** — `s = 1 → 2`, split as `4·diag + 8·kernel` in the raw κ-parametrization.
5. **The combined-XC `f_xc` guard** — `drop_correlation_if_combined` in `src/dft/analytic_hessian.cpp` (`DFT_ANALYTIC_FXC_HESSIAN.md` invariant 3a).
6. **The hybrid K term** — RKS `-0.5·(c_fr·K_C + c_sr·K_SR)`, UKS `-1.0·(...)` per spin, built from the direct (or RI-JK) K builders.
7. **Meta-GGA response and VV10 refusal** — τ-dependent meta-GGAs route through `UKSXCKernel` in `build_ks_orbital_hessian_op` and `build_uks_orbital_hessian_op`; VV10 is refused in `src/dft/capabilities.cpp`.
8. **The one-time PCM/SAO/UKS-level-shift warning** and the **switch trigger** (structural copy of RHF's).

## Regression gates

| gate | what |
|---|---|
| `water_rks_lda_soscf_631g` | RKS LDA: SOSCF == DIIS to 1e-9; `dft_soscf_last_gradient ≤ 5e-4` (superlinear post-scale-fix) |
| `water_rks_pbe_soscf_puredeadband_631g` | pure-SOSCF PBE at `tol 1e-11` converges via the deadband, not `max_cycles` |
| `water_rks_b3lyp_soscf_631g` | RKS global hybrid: energy == DIIS to 1e-9, no hybrid-blocked warning, superlinear |
| `water_rks_hse06_soscf_631g` | RKS range-separated hybrid: same, `≤ 5e-5` (the `c_sr` K branch tightens it ~9×) |
| `h2o_cation_uks_pbe0_soscf_631g` | UKS global hybrid on a clean single-minimum doublet: energy == DIIS to 1e-9, superlinear |
| `dft_analytic_hessian_polarized_production` :: `check_combined_no_double_count` | the `correlation_functional` arg is inert for a combined XC functional (B3LYP, PBE0), RKS + polarized |
| `dft_gga_hessian_selfcheck` + polarized twin | T1..T5 `δV_xc` vs grid-level FD for PBE, B88, and LYP |

Every `dft_soscf_last_gradient` gate was non-vacuity-verified against the relevant mutation (kernel weight `2 → 1`, or dropping the `c_sr` K branch).

## Remaining architecture concern

### Wall-clock: RKS ≈ break-even, UKS a clear win (at modest sizes)

Historical comparison of one call to the analytic `h_op` against one call to the former FD-kernel full-Hessian build, alongside real `ah_iters`. The former FD oracle's per-Newton-step cost was `≈ fd_kernel_full` regardless of `ah_iters`; the analytic path's is `ah_iters × analytic_call`.

**RKS:**

| system | `nov` | analytic (1 call) | former FD-kernel (full) | crossover `ah_iters` | real `ah_iters` |
|---|---|---|---|---|---|
| water/6-31G/PBE | 40 | 0.131 s | 0.513 s | ≈3.9 | 6, 7, 4 |
| water/cc-pVDZ/PBE | 100 | 0.141 s | 2.131 s | ≈15.1 | 4, 23, 10 |

**UKS:**

| system | `nova`/`novb` | analytic (1 call) | former FD-kernel (full) | crossover `ah_iters` | real `ah_iters` |
|---|---|---|---|---|---|
| water/STO-3G/PBE triplet | 6 / 12 | 0.017 s | 0.155 s | ≈9.2 | 3, 3, 3 |
| water/6-31G/PBE triplet | 42 / 36 | 0.018 s | 0.50 s | ≈28 | 5, 6, 7 |
| water/cc-pVDZ/PBE triplet | 114 / 84 | 0.064 s | 2.06 s | ≈32 | 8, 10, 10 |

The `O(1)` vs `O(n_occ·n_virt)` asymptotic argument is real; the analytic path is the only path that scales to a large orbital space where a full dense build becomes prohibitive. The hybrid K term adds one direct (or RI-JK) sweep per Krylov iteration — same cost class as the `δJ` sweep already there.

### Not done

- **PCM, SAO/symmetry** — fall back to DIIS with a warning. PCM needs the reaction-field response; SAO needs the block-diagonal response.
- **VV10** — refused by `src/dft/capabilities.cpp` until the VV10 second derivative is implemented in the response kernels.
- **`scf_soscf_diis_tol` DFT-specific default** — not required (`_scf_soscf_diis_tol = 0.0`, SOSCF is opt-in; the criterion mechanism is verified working).
- **The large-`nb` motivation** is unreproduced for RKS (cluster access); measured and positive for UKS at modest sizes.
