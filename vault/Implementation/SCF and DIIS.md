---
name: SCF and DIIS
description: RHF/UHF/ROHF SCF loop implementation, guesses, DIIS, stability follow-up
type: implementation
priority: medium
include_in_claude: true
tags: [scf, rhf, uhf, rohf, diis, convergence]
---

# SCF and DIIS

## Loop Structure

Standard SCF flow:
1. Build H_core = T + V_ne (one-electron integrals, computed once)
2. Form orthogonalizer X from S (canonical or symmetric)
3. Build initial guess density P (core Hamiltonian diagonalization or SAD)
4. Iterate:
   - Build J (Coulomb) and K (exchange) from P + ERIs
   - Build the effective Fock operator for the active reference:
     - RHF: `F = H_core + 2J - K`
     - UHF: `F_α = H_core + J - K_α`, `F_β = H_core + J - K_β`
     - ROHF: Roothaan-type effective Fock assembled from α/β blocks
   - DIIS: push (F, e=FPS-SPF) onto queue, extrapolate
   - F' = X†FX → diagonalize → {C', ε}
   - C = XC', recompute P from occupied MOs
   - Check ΔE and ‖ΔP‖_max convergence

`src/scf/scf.cpp` owns the RHF/UHF/ROHF implementations; `src/scf/sad.cpp` owns the SAD initial guess.

## SAD Guess

Added after commit 733fb31. Projects stored minimal-basis atomic densities onto the working basis to form a reasonable starting P without solving H_core first. Greatly improves convergence for heavier atoms and larger bases.

The checkpoint system also supports `guess density` and `guess full`, including cross-basis projection through the shared checkpoint machinery.

## DIIS

DIIS queue size configurable (default 8, set via `diis_dim`). Error vector `e = FPS - SPF` in the AO basis. Builds the B matrix from error inner products, solves the Pulay system for weights, and extrapolates the Fock matrix. `diis_restart` can clear the subspace when the error spikes.

## UHF

Uses two `SpinChannel` objects (alpha, beta). Each has its own Fock matrix, density, MO coefficients. J built from total density P_α + P_β; K built separately per spin. DIIS runs independently per spin channel but uses the same queue index.

## ROHF

`run_rohf` in `src/scf/scf.cpp` uses:
- separate α/β densities for the occupied spaces,
- a shared spatial-orbital diagonalization path,
- a Roothaan effective Fock for DIIS and orbital updates,
- an orbital reordering helper to keep closed/open/virtual spaces in Aufbau order.

ROHF is available for SCF and checkpoint/restart workflows, but downstream support is narrower than RHF/UHF: FCI, CASSCF, and RASSCF accept ROHF references, and analytic gradients / geomopt / frequencies are implemented in **both** the Cartesian and spherical bases (see Gradients and GeomOpt → ROHF Analytic Gradient). MP2 on an ROHF reference runs as semicanonical ROMP2 (`romp2_kernel`, single points; `SCF::semicanonicalize_rohf` in `src/scf/semicanonical.{h,cpp}`). ROHF stability analysis and the static polarizability run on the ROHF orbital Hessian (see below; `rohf_polarizability` in `src/populations/polarizability.cpp`). Coupled cluster takes ROHF as determinant-space UCCSD (small systems) and on the generated UCC kernels, which keep the f_ov terms (`uccsd_gen`, generated UCC at any rank, Λ, 1-RDM, and `uccsd(t)` on semicanonical orbitals); the hand-written tensor CC and PCM still reject ROHF; ROHF SOSCF runs on the ROHF orbital Hessian, through the window and step solve RHF and UHF share (`SoscfWindow`, `soscf_step`).

## Stability Analysis

`src/scf/stability.{cpp,h}` implements post-SCF orbital-Hessian checks for converged RHF, UHF and ROHF references:
- RHF: real-internal singlet, complex-internal singlet, and external triplet channels
- UHF: spin-conserving internal plus a diagonal-approximation external GHF check
- ROHF: internal, on `Correlation::OrbitalHessian::rohf` over the closed→open, closed→virtual and open→virtual rotations of the common orbitals, reported as half its eigenvalue (the RHF scale; PySCF `rohf_internal` / 4). No ROHF → UHF channel: ROHF is not a stationary point of UHF.

With `stability_follow .true.`, the driver rotates along the lowest unstable mode and re-runs SCF. For RHF external triplet instabilities, the restart promotes the reference to UHF before re-converging; ROHF rotates its common orbitals by the full generator. `check_stability` (`src/hf_driver.cpp`) re-runs the analysis after each follow and follows again while unstable, up to four times: one follow can land on another saddle (NO2 / STO-3G ROHF needs two, as PySCF does). `planck-dft` follows once. Every follow, HF and KS, runs the mode and its negative (`SCF::follow_both_directions`) and keeps the lower energy: the eigenvector's sign is arbitrary and differs between machines, and the two directions can reach different minima.

## Key Files

- `src/scf/scf.cpp` — RHF/UHF/ROHF loops
- `src/scf/sad.cpp` + `sad.h` — SAD guess
- `src/scf/diis.cpp` — DIIS implementation
- `src/scf/stability.cpp` + `stability.h` — wavefunction stability analysis / follow
- `src/integrals/os.cpp` — ERI computation (Obara-Saika)
- `src/integrals/rys.cpp` — ERI computation (Rys quadrature)
