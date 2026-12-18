# What would CASSCF nuclear gradients take?

Scope, 2026-12-18. Nothing is implemented. It expires when the work lands: rewrite it then as the answer. Until then `hartree-fock` refuses CASSCF and RASSCF derivatives ([CAPABILITIES.md](CAPABILITIES.md)); before that refusal they silently used the Hartree-Fock gradient.

## Short answer

The state-specific gradient is small. A converged CASSCF energy is stationary in both orbitals and CI coefficients, so there is no response equation, and Planck already has every ingredient. The formula below was prototyped and matches PySCF to 9e-15 Ha/Bohr.

The risk is elsewhere: **CASSCF has several solutions, and an optimization or frequency run must stay on one of them.** That needs its own step, before either workflow is enabled.

State-averaged gradients need a response solve. RASSCF needs one too, or an optimizer change. Both come later.

| Step | Delivers | Depends on |
| --- | --- | --- |
| 1 | State-specific CASSCF `calculation gradient` | the refusal (B2) |
| 2 | Following one solution; then optimization, frequencies, imaginary-mode following | 1 |
| 3 | State-averaged CASSCF, gradient of a chosen root | 1 (2 for its workflows) |
| 4 | RASSCF | 1 |
| 5 | RI-CASSCF | 1 |

Steps 1 and 2 are the useful minimum. Steps 3 to 5 are independent of each other.

## The state-specific gradient

With `D_c = 2 C_c C_cᵀ`, `D_a = C_a γ C_aᵀ`, `D = D_c + D_a` and generalized Fock `F`:

    dE/dR = Σ D dh/dR − Σ W dS/dR + (two-electron term) + dV_nn/dR
    W     = C_occ ½(F + Fᵀ) C_occᵀ

The two-electron density has two parts:

- **Mean-field:** core-core and core-active, which is the closed-shell `J − ½K` form of `(D, D)` minus that of `(D_a, D_a)`.
- **Active:** the 2-RDM `Γ_tuvw`, carried to the AO basis.

Carrying `Γ` to the AO basis directly would cost an nb⁴ array. It is avoidable: the integrals see only the pair-symmetric part of `Γ`, which as a matrix over `(tu|vw)` has at most `n(n+1)/2` non-zero eigenvalues. Then `Γ = Σ_k λ_k P^k ⊗ P^k`, and each term is a Coulomb-like product of two AO matrices. CAS(4,4) has 10 terms, CAS(8,8) 36 and CAS(12,12) 78.

### What the prototype shows

`tests/pyscf/casscf_gradient_prototype.py`, PySCF 2.15.0, Ha/Bohr:

| Case | Against PySCF | Against energy differences (one component) | HF minus CASSCF gradient, largest |
| --- | --- | --- | --- |
| LiH CAS(2,2) STO-3G | 1.1e-16 | 8e-8 | 0.0091 |
| Water CAS(4,4) STO-3G | 1.3e-15 | 3e-8 | 0.0388 |
| H2O2 C1 CAS(4,4) 6-31G\*, spherical | 8.9e-15 | 7e-8 | 0.0514 |

The last column is the size of the error in what Planck used to print. The tightest H2O2 run (orbital gradient 1e-7) was not flagged as converged by PySCF; the energy difference confirms its gradient.

The gradient error is first order in the remaining orbital gradient. At `conv_tol_grad` 1e-5 it was at most 1.9e-7, and at 1e-6 at most 2.8e-8. Planck's default `tol_mcscf_grad` is 1e-5, and its norm is not defined the same way, so step 1 measures this again.

### What exists and what is missing

| Piece | State |
| --- | --- |
| `γ`, `Γ` | `compute_1rdm`, `compute_2rdm` ([rdm.h](../src/post_hf/ci/rdm.h)) |
| `F_I`, `F_A`, `Q` | in the final `McscfState` of `run_mcscf_loop`, then discarded |
| `D dh`, `W dS`, ECP | `Gradient::one_electron_gradient` |
| Two-electron contraction | `Gradient::two_electron_gradient`, which takes any `Γ(p,q,r,s)` |
| Spherical basis | lift `D`, `W` and each `P^k` once, as the MP2 gradient does |
| Published densities | **missing**: only orbitals, occupations and energies leave the loop |
| The assembly | **missing** |

## Steps

### 1. State-specific gradient

- Publish `C`, `n_core`, `γ`, `Γ` and the generalized Fock in `Calculator::Results`, which every geometry move clears.
- Add `post_hf/casscf/gradient.{h,cpp}`: `compute_casscf_gradient`. It belongs with the CASSCF sources the executables compile.
- Call it from `run_gradient`, and allow the workflow in the support table for one root, conventional integrals and no PCM.
- Refuse a run whose generalized Fock is not symmetric to a stated tolerance: that is the stationarity the formula assumes. This also catches a plateau exit that is not stationary.

**Gates:** PySCF on water, C1 H2O2 (12 independent components), ROHF O2 and OH, spherical 6-31G\*, and HI with its ECP, to 1e-7; energy differences on C1 H2O2; with no correlation in the active space (every active orbital doubly occupied), the RHF gradient; identical results at one and four threads. Mutations: drop the active term, double it, and use `F` instead of its symmetric part.

### 2. Following one solution

Evidence that this matters: from the same start, PySCF converges water CAS(4,4)/STO-3G to three different solutions depending only on the tolerance, and reports each as converged:

| `conv_tol_grad` | Energy / Eh | Active occupations |
| --- | --- | --- |
| 1e-3 | -74.96467799 | 1.998 1.982 0.019 0.001 |
| 1e-4 | -74.54455216 | 1.982 1.000 1.000 0.018 |
| 1e-5 and tighter | -74.98480713 | 1.982 1.979 0.021 0.018 |

Planck's own SA-2 water case shows the same sensitivity ([Completion](../vault/Status/Completion.md)). In a finite-difference Hessian one such switch ruins a whole column.

Three things are wrong today for a displaced geometry, found by reading:

- `_cas_mo_coefficients` survives a geometry move and would be used as the start as it is, although it is no longer orthonormal in the new overlap. It must be Löwdin-orthonormalized.
- `Opt::run_scf_gradient` runs the SCF and then MP2 or the HF gradient. It has no CASSCF branch.
- The optimization ends with a symmetry-enabled SCF that publishes the SCF energy as `total_energy`. CASSCF stores its energy in that field, so the final energy would become the Hartree-Fock one.

Work: start each geometry from the previous orbitals; compare the new solution with the old one (active-space overlap and natural occupations) and stop with a message when it has changed; keep the CASSCF energy through the final SCF; tighten `tol_mcscf_grad` for derivative runs.

**Gates:** water and C1 H2O2 optimizations against PySCF's optimizer; frequencies against second differences of PySCF gradients; a stretched bond where the HF orbital order changes, which must either follow the solution or stop; a test that forces a switch and checks that it stops.

### 3. State-averaged CASSCF

Only the averaged energy is stationary, so one root's gradient needs Lagrange multipliers. Leaving them out is wrong by 0.031 Ha/Bohr on water SA-2 CAS(4,4)/STO-3G, for both roots.

The multipliers solve the CI-relaxed state-averaged orbital Hessian, which the optimizer already applies ([response.cpp](../src/post_hf/casscf/response.cpp)). Its solver cannot be reused as it is: it builds optimization steps, so it caps them and clamps negative eigenvalues. The operator should be exposed and solved with the shared GMRES. The gradient is then the step 1 assembly with effective densities: the root's own, the multiplier-rotated averages, and the CI transition densities. `compute_2rdm_bilinear` gives the two-particle ones; the one-particle version is missing.

Start with equal weights. Choosing the root needs an input keyword.

**Gates:** PySCF `sacasscf` for both roots of water and ethylene SA-2; the weighted sum of root gradients equals the gradient of the averaged energy, which needs no multipliers; energy differences of each root.

### 4. RASSCF

`non_redundant_pairs` rotates core, active and virtual orbitals only. A RAS energy also depends on rotations between RAS1, RAS2 and RAS3, which Planck never optimizes, so it is not stationary and the step 1 formula does not apply. Either the optimizer gains those rotations, which changes RASSCF energies, or the gradient gains their response. **Open decision;** the first is cleaner.

### 5. RI-CASSCF

The fitted energy needs the fitted gradient: an exact-integral one is inconsistent with it. The 3-center machinery exists for RI-JK and RI-MP2, and the separable active term maps onto it. Refused until then.

## Not in scope

Nonadiabatic couplings, conical-intersection searches, PCM, analytic CASSCF Hessians, and FCIQMC densities.

## Not measured

Cost. Per integral quartet the active term adds one product per eigenvalue, so it should be small for CAS(4,4) and noticeable for CAS(12,12). Step 1 times it against the RHF gradient and against the CASSCF run itself.
