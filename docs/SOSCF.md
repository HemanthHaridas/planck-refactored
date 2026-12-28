# RHF SOSCF Architecture Note

Status lives in `vault/Status/Completion.md` and `vault/Status/Open Work.md`.

This file answers one architecture question:

**Does a second-order (augmented-Hessian) orbital step reduce RHF SCF iteration count without changing the converged energy, and what does it take to extend it beyond RHF?**

## Short answer

Yes. RHF SOSCF reuses the generic augmented-Hessian (CIAH) solver (`solve_augmented_hessian`) and applies the matrix-free orbital Hessian (`Correlation::OrbitalHessian::rhf`, `docs/SCF_ORBITAL_HESSIAN_OPERATOR.md`), needing only the callbacks that supply a gradient and a Hessian-vector product. Three real defects were found and fixed by direct measurement during the work — none of them in the reused solver machinery itself, all in how this new caller drove it. SOSCF composes cleanly with the SAD initial guess (verified, no interaction).

Beyond RHF, **UHF, RKS, and UKS SOSCF have all landed** (`docs/SOSCF_UHF.md`, `docs/SOSCF_DFT.md`). KS SOSCF supports LDA, GGA, meta-GGA, and global and range-separated hybrids (VV10 is refused up-front by `src/dft/capabilities.cpp`; PCM and SAO fall back to DIIS with a warning). **ROHF SOSCF has landed too** (2026-12-28, below), on the ROHF orbital Hessian. The window and the step solve are one mechanism the RHF, UHF and ROHF loops share.

## Where the logic lives

- `src/scf/scf.cpp` — `SoscfWindow` (start, duration and the DIIS restart after the window) and `soscf_step` (the CIAH solve with the |g|-scaled start tolerance and the 0.20 cap), shared by the SOSCF branches inside `run_rhf`, `run_uhf` and `run_rohf`; each branch supplies only its gradient, its `OrbitalHessian` and its canonicalization
- `src/post_hf/orbital_hessian.{h,cpp}` — `Correlation::OrbitalHessian` (`rhf` and `uhf`), the shared matrix-free orbital Hessian (one Fock build per action, exact or RI-JK to match the SCF; replaced the deleted dense `build_rhf_cphf_matrix` and `build_uhf_cphf_matrix`)
- `src/scf/aug_hessian.h` — `solve_augmented_hessian`, the generic CIAH solver (reused unchanged)
- `src/scf/orbital_rotation.cpp` — `apply_orbital_rotation`, the Cayley-transform-plus-Löwdin-cleanup step (reused unchanged)
- `src/base/types.h` — `scf_soscf_start`, `scf_soscf_cycles`, `scf_soscf_diis_tol`, `scf_soscf_min_iter`

## What invariants matter

### 1. The orbital gradient and Hessian must be evaluated in the previous iteration's basis against the current Fock

Diagonalizing the current Fock first and then reading the occupied-virtual block off the result gives a gradient that is zero by construction — that is what diagonalizing means — regardless of how far the SCF actually is from convergence. A run built this way "worked" in the sense of reaching the right energy, but only because the resulting Newton step was real but minuscule; it took *more* iterations than plain DIIS, the opposite of the point.

Design rule:

- Persist the MO basis from the previous iteration (`C_soscf_prev`, `eps_soscf_prev`) and build the gradient/Hessian against it, contracted with the *current* Fock. The Newton step produces the new `C` directly; no diagonalization happens on a SOSCF iteration at all.

### 2. The gradient and Hessian must be scaled consistently with each other, not just individually plausible

A Newton step depends only on the ratio `g/H`. Deriving the gradient prefactor by pattern-matching a reference implementation's own convention (PySCF's `g = 2·F_mo`) while pairing it with a *different* Hessian (this codebase's unscaled CPHF convention, where `g_true = 4·F_mo` and `H_true = 4·A`) silently produces a step that is off by whatever factor separates the two conventions — in this case exactly 2×, which compounds every iteration.

Design rule:

- Do not trust a gradient/Hessian pairing derived by matching each side to a different external reference independently. Verify the pairing directly: perturb the orbitals by a small `κ` in one direction, compute the actual energy `E(κ)` numerically, and check that the analytic gradient and Hessian reproduce the finite-difference gradient and second derivative of that same numerical energy. This is the only check that cannot be fooled by two individually-plausible-looking but mutually-inconsistent conventions.
- Using `g = F_mo(a,i)` unscaled against `OrbitalHessian::rhf` unscaled preserves the exact `4·F_mo / (4·A)` Newton step.

### 3. A generic solver's tuning defaults do not transfer across callers with different problem scales

`aug_hessian.h`'s `ah_start_tol` default (`2.5`) is a fixed absolute residual threshold tuned for CASSCF's orbital gradients, which run `O(1–10)`. RHF SOSCF's gradient is typically `O(0.001–1)` — two to three orders of magnitude smaller — so the same constant is satisfied after exactly one Krylov iteration on every single call, regardless of how far from converged the run actually is. The AH solver never gets to refine its subspace into a genuine multi-vector Newton direction, so what looks like "the Newton method" is actually a sequence of single-vector Krylov approximations — correct in direction, but converging only linearly rather than the superlinear rate a real Newton step gives near the minimum. Measured directly: pure SOSCF took roughly 290 iterations to reach machine precision on water/6-31G before this was found and fixed; 8 iterations after.

The same trap came back twice more, near convergence (2026-12-28). Both of the solver's exits must be relative to ‖g‖, never absolute:

- **The start tolerance's floor.** It was `max(1e-8, 0.1·‖g‖)`. Below ‖g‖ = 1e-7 the floor is met by one Krylov vector, the step is near steepest descent, and ‖g‖ zigzags near 1e-9. Now it is `0.1·‖g‖`.
- **The eigenvalue-change exit.** The bordered eigenvalue scales as ‖g‖² (≈ −½ gᵀ H⁻¹ g), so the solver's absolute `ah_conv_tol = 1e-12` fired after two vectors once ‖g‖ < ~1e-6, whatever the residual, and each step removed only ~40 % of the gradient. It is now `min(1e-12, 1e-6·‖g‖²)`, which is unchanged above ‖g‖ = 1e-3.

With both, pure SOSCF on water/6-31G RHF went from 84 to 13 iterations (‖g‖ quadratic to ~5e-6, then linear at ~0.6 per iteration); UHF and ROHF on the C1 water cation from 195 and 115 to 12. ‖g‖ now falls ~15× per iteration down to 1e-12. The default window is unchanged: the seven windowed RHF/UHF/ROHF SOSCF cases give identical logs and results JSON (`tests/log_gate.py`). Gated by `water_rhf_soscf_pure_631g`, `water_cation_uhf_soscf_pure_631g` and `water_cation_rohf_soscf_pure_631g` (≤ 20 iterations; the old code takes 84, 195 and 115). Both exits live in `soscf_step`, the one SOSCF step all three HF loops use; the generic solver, which CASSCF also drives, is unchanged.

Design rule:

- Scale a reused solver's own internal tolerances to the caller's actual problem scale (here, `0.1·‖g‖` and `1e-6·‖g‖²`) rather than trusting a default tuned for a different caller. That includes floors: an absolute floor on a relative tolerance brings back the same failure at the end of the run. A generic solver's callback interface being reusable does not mean its tuning constants are.

### 4. A missing trust-region cap lets an early, unreliable Newton step diverge

Every existing CASSCF caller of `solve_augmented_hessian` caps the returned step element-wise before applying it, because the Krylov subspace can produce a large step where the local quadratic model is a poor approximation to the true energy surface — expected far from convergence, which is exactly where SOSCF's early iterations operate. Omitting the cap let early iterations take unboundedly large rotations that made the gradient worse each step rather than better.

Design rule:

- Any new caller of `solve_augmented_hessian` must cap the step the same way the existing callers do (element-wise at a fixed bound, `kSoscfMaxRot = 0.20` here, matching CASSCF's own `mcscf_max_rot` default) rather than assuming the solver self-limits.

### 5. SOSCF is a transient accelerator, not a permanent replacement for DIIS

Matching ORCA's own SOSCF/DIIS handoff: SCF starts with DIIS, switches to a small, fixed number of second-order iterations once triggered, then hands control back to DIIS to finish. Run to full, unbounded convergence with no handoff at all, SOSCF does reach the same energy as DIIS (verified on water/6-31G and H2/6-31G), but the transient-window default remains faster in practice on the systems checked so far.

Design rule:

- DIIS's subspace must be cleared on handoff back from SOSCF — its stored `(F, error)` history predates the orbital rotations SOSCF just applied and would otherwise corrupt the next extrapolation.

## What was fixed

The three defects above were each confirmed by an actual divergent or slowly-converging run, not found by static code review:

1. SOSCF was originally layered on top of DIIS's own diagonalization every iteration (double-stepping the orbitals) instead of replacing it for the duration of the window.
2. The orbital gradient/Hessian pairing was corrected from `g = 2·F_mo` (paired with an unscaled Hessian, a 2×-too-large step) to `g = F_mo` paired with the same unscaled Hessian — settled by the finite-difference check in invariant 2, not by re-deriving from a reference implementation a third time.
3. `aug_hessian.h`'s `ah_start_tol` is now scaled to `0.1·‖g‖` for the SOSCF caller specifically, rather than left at the CASSCF-tuned fixed default, and its eigenvalue-change exit to `min(1e-12, 1e-6·‖g‖²)` (invariant 3; the first version, `max(1e-8, 0.1·‖g‖)` with the absolute 1e-12, left pure SOSCF linear below ‖g‖ ~1e-6).
4. The original dense `build_rhf_cphf_matrix` path was replaced by the matrix-free `Correlation::OrbitalHessian` operator (`docs/SCF_ORBITAL_HESSIAN_OPERATOR.md`), keeping the exact same mathematical Hessian and scaling convention while avoiding an AO ERI tensor build during direct SCF.

## Validation strategy that should remain in place

- Same-energy check to all 10 printed digits against pure DIIS, on every mode: fixed-iteration window, DIIS-error-criterion window, and pure unbounded SOSCF. Verified on water/6-31G and H2/6-31G, and under RI-JK via the operator's `SCF::two_electron_fock` dispatch.
- The one-time finite-difference derivation probe (`PLANCK_SOSCF_FD_CHECK`) was removed once the gradient/Hessian convention was settled (per the project-wide rule that debug probes either become standalone tests or are removed). The ongoing gate is the SOSCF-vs-DIIS energy-agreement regression cases plus `planck-ri-cphf-matrix` verifying `OrbitalHessian` against a dense reference to `4.5e-16`.
- Default runs with SOSCF off (`scf_soscf_start=0`, `scf_soscf_diis_tol=0.0`) stay bitwise unchanged.
- SAD + SOSCF composition verified directly: converges to the identical energy as SAD + DIIS on water/6-31G. SAD only sets the initial density before the iteration loop starts; SOSCF's own state is independent of how the density was initialized, so no interaction was expected or found.

## What was measured but not resolved

**The full `scale.json` baseline ladder (`nb ∈ {104, 156, 208, 312, 416}`, serial, water chains) was not reproduced** — the source data came from a 32-core cluster node (`notch386`), and the largest points are not reproducible on a laptop in reasonable time. Correctness was instead verified directly against finite differences of the true energy (invariant 2) and against exact energy agreement with DIIS. The DIIS-error switch criterion was verified on small systems only: water/6-31G (14 vs 15 DIIS iterations) and H2/6-31G (5 vs 11).

## Extensions beyond RHF

- **UHF SOSCF is landed** — `docs/SOSCF_UHF.md`. Shares `Correlation::OrbitalHessian::uhf`, per-spin Cayley rotation on one shared step vector, `g_true = 2·g_used` / `H_true = 2·A` (unscaled `g = F_mo` against unscaled `Amat`).
- **RKS and UKS SOSCF are landed** — `docs/SOSCF_DFT.md`. The KS orbital Hessian (`src/dft/ks_orbital_hessian.{h,cpp}`) applies `diag_term ⊙ x + s·(J_packed + xc_packed + K_packed)` with an analytic `f_xc` contraction (`docs/DFT_ANALYTIC_FXC_HESSIAN.md`). Supports LDA, GGA, meta-GGA, and global and range-separated hybrids (VV10 is refused by `src/dft/capabilities.cpp`; PCM and SAO fall back to DIIS with a warning).
- **ROHF SOSCF is landed** (2026-12-28). One real rotation of the common orbitals over the three nonredundant blocks (virtual ← closed, virtual ← open, open ← closed) on `Correlation::OrbitalHessian::rohf` (A = ½ ∂²E). The gradient is g_pq = Σσ (nσ_q − nσ_p)(C_prevᵀ Fσ C_prev)_pq, half of ∂E/∂κ (`docs/ROHF_ANALYTIC_HESSIAN.md`), so (g, A) is the Newton pair halved: the CIAH step is invariant under scaling both. In the closed-shell limit it is the RHF pair (F_mo, A_RHF) doubled. After the step the orbitals are canonicalized on the Roothaan Fock inside the closed, open and virtual spaces only; `_reorder_rohf_orbitals`, which picks the open shells by α energy, is skipped on SOSCF iterations because it could swap an open and a virtual orbital. Gates: the energy equals DIIS's to every printed digit with the window (C1 water⁺ 6-31G and spherical 6-31G\*, the DIIS-error trigger, RI-JK), and pure SOSCF converges triplet O2 / STO-3G in 5 iterations against DIIS's 11 (`o2_rohf_soscf_sto3g`); with the gradient's sign flipped it does not converge in 50. SAO and PCM fall back to DIIS, as for RHF and UHF. Moving RHF and UHF onto the shared `SoscfWindow` / `soscf_step` left their SOSCF logs and results JSON identical (`tests/log_gate.py`, 1 and 4 threads).

## What NOT to do

- **Do not write a second augmented-Hessian solver.** `aug_hessian.h` is generic by construction and validated by the CASSCF gate suite. If it needs a change to serve a new caller, change it there.
- **Do not touch the DIIS path's behavior when SOSCF is off.** The default emit (`scf_soscf_start=0`, `scf_soscf_diis_tol=0.0`) must stay bitwise identical; every existing regression depends on it.
- **Do not judge success on wall-clock alone.** The primary claim is iterations; wall-clock mixes in the per-iteration cost of the Hessian-vector products.
- **Do not assume the UHF or ROHF orbital Hessian is a straightforward generalization of the RHF one without checking.** ROHF specifically is not — the same trap the ROHF analytic gradient already hit once.
- **Do not skip the finite-difference check when extending this to a new reference type or method.** It is the only check that catches a gradient/Hessian pairing that is individually plausible on each side but mutually inconsistent — exactly the defect that caused the 2× overshoot here, and it would not have been caught by code review alone.
