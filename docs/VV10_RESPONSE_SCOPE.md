# Scope: VV10 in the response workflows

Scoped 2027-01-01, revised the same day. Open Work section H, item 2. Nothing here
is built. When it lands, fold it into `docs/META_GGA_SCOPE.md` ("VV10") and
`docs/TDDFT.md`.

## Short answer

- **Today** TDDFT, SOSCF, stability, polarizability and Raman refuse ωB97M-V,
  B97M-V and ωB97X-V by name. Energies, gradients and frequencies run.
- **Plan (decided 2027-01-01): run them without VV10 in the response kernel, and say
  so in the output.** The SCF keeps VV10. About 20 lines and seven cases.
- **That is common practice.** PySCF does the same by default. A benchmark of 43
  functionals found that VV10 changes the average TDDFT error by less than 0.01 eV
  (arXiv 2202.13208).
- **A fast exact kernel is possible** (Part B). On a coarser grid of its own, one
  pass costs about as much as the VV10 part of an SCF iteration, and the grid
  error is under 0.01 meV in water. It is optional, and can replace the notice
  later with no other change.

## How much VV10 matters here

PySCF 2.15.0, with and without the VV10 second derivative. VV10 is in the SCF both
times. Small grids: these are sizes, not reference values.

| Quantity, 6-31G\* | Change from VV10 |
|---|---|
| water ωB97M-V, four lowest singlets | +1.12, +1.01, +1.01, +1.00 meV |
| water ωB97M-V, four lowest triplets | 0.00 meV |
| α_zz: water ωB97M-V, water B97M-V, water⁺ ωB97M-V | −0.034, −0.033, −0.022 % |
| lowest (A + B) eigenvalue, the same three | +8.3e-5, +8.2e-5, +7.3e-5 Ha |

Triplets are exactly unaffected, because VV10 depends on the total density only.

**Who includes it**

| Use | Practice found |
|---|---|
| TDDFT | PySCF: left out by default, with a warning (`exclude_nlc = True`) |
| second-order SCF | PySCF: always left out |
| frequencies | Q-Chem has analytic VV10 second derivatives (arXiv 2208.14639) |
| ORCA; Q-Chem's TDDFT | not found |

Excited states held together by dispersion, such as excimers, may be an exception.
That was not measured.

## Part A: leave it out, with a notice

- **Lift the refusals.** The VV10 row of `FUNCTIONAL_SUPPORT`
  (`src/dft/capabilities.cpp`) restricts nothing else, so it is deleted.
- **The notice.** `build_spin_conserving_ks_hessian` (`src/dft/ks_response.cpp`) is
  the one operator behind TDDFT, stability and the polarizability. It logs a
  warning there when the functional has VV10:

      The response kernel leaves out VV10 (the SCF includes it). Typical effect:
      a few meV on singlet excitations, 0.03 % on polarizabilities.

  Triplet TDDFT prints nothing, since nothing is missing.
- **Stability.** VV10 raised the lowest eigenvalue by about 1e-4 Ha. When an
  eigenvalue is within 2e-4 Ha of zero, add that the verdict is not certain.
- **SOSCF** needs no warning. Its Hessian only steers the steps, and the gradient
  keeps VV10, so the converged energy is the same. One informational line.
- **Nothing to add to f_xc.** libxc's kernel for these functionals has no VV10 part,
  and the SCF already treats the two separately.
- **The results JSON** gets a flag, so a script can see that the term is missing.

**Still refused:** the analytic KS Hessian for these functionals (section D), and PCM
response. Raman runs through the semi-numerical Hessian.

| Case | Reference |
|---|---|
| water ωB97M-V TDDFT singlets and triplets | PySCF, default settings |
| water ωB97X-V TDA (GGA-based) | PySCF, default settings |
| water⁺ ωB97M-V TDDFT, UKS, spherical | PySCF, default settings |
| water B97M-V polarizability | PySCF CPKS, `gen_response(with_nlc=False)` |
| water ωB97M-V stability | PySCF, `gen_response(with_nlc=False)` |
| water ωB97M-V with SOSCF | the DIIS energy, to 1e-9 Eh; record the iterations |
| `water_wb97mv_vv10_rejected` | becomes the TDDFT case; the notice is checked in the log |

`tests/dft_capabilities.cpp` changes its expectations for VV10.

## Part B: the exact kernel, made fast (optional)

### The equations

With g_i = ω_i R² + κ_i and Φ = −3 / (2 g_i g_j (g_i + g_j)), `evaluate_vv10` forms
F_i = Σ_j w_j ρ_j Φ, U_i = Σ_j w_j ρ_j ∂Φ/∂κ_i and W_i = Σ_j w_j ρ_j ∂Φ/∂ω_i. Their
change under a trial density is

    δF_i = Σ_j w_j [Φ δρ_j + ρ_j Φ_gj δg_j] + U_i δκ_i + W_i δω_i
    T_ij = w_j [Φ_gi δρ_j + ρ_j Φ_gigj δg_j],   δg_j = δκ_j + R² δω_j
    δU_i = Σ_j T_ij    + A_i δκ_i + B_i δω_i
    δW_i = Σ_j R² T_ij + B_i δκ_i + C_i δω_i

A, B and C are second-derivative sums at the ground density, computed once. A Python
version of these equations reproduces PySCF's `get_vnlc_resp1` to 8e-14 relative, on
six trial densities.

### What makes it slow, and what was tried

Every pair of grid points is visited in each pass, for every trial vector. On the
VV10 grid the SCF uses, benzene has 1.7e10 pairs.

| Idea | Result | Verdict |
|---|---|---|
| A coarser grid for the response only | error ≤ 0.007 meV with 11 times fewer pairs | **works** |
| Interleaved vectors, shared pair quantities | 18 vectors cost 2.6 times one | use it |
| Single precision in the pair loop | 3e-7 relative error, 1.5 to 1.8 times faster at 18 to 36 vectors | worth it |
| Distance cutoff | at 8 bohr 91 % of water's pairs remain, with 2.5 % error | no use for small molecules |
| Low-rank compression from sampled points | 40 % error at rank 400 | fails |

**The grid** (PySCF level, error of the full second variation against level 3):

| Level | Water points | Pairs | Largest error, three orbital pairs |
|---|---|---|---|
| 0 | 2,328 | 1/210 | 0.071 meV |
| 1 | 10,128 | 1/11 | 0.007 meV |
| 2 | 21,952 | 1/2.4 | 0.001 meV |
| 3 (the SCF's) | 33,704 | 1 | – |

It holds for larger systems. The second variation, in meV, for two orbital pairs:

| | Level 0 | Level 1 | Level 2 |
|---|---|---|---|
| water dimer / 6-31+G\* | 0.272, 2.563 | 0.274, 2.512 | 0.271, 2.521 |
| benzene / 6-31G | 6.530, 11.611 | 6.501, 11.624 | 6.500, 11.600 |

The energy needs the fine grid, because it is a large number wanted to 1e-8 Ha. This
term is a few meV, so 1 % of it is enough.

### Is it comparable to the SCF?

**Yes, on level 1.** A stand-alone C++ loop, 4 threads, scaled to benzene:

| Vectors in a pass | Full grid | Level 1 | Level 1, single precision |
|---|---|---|---|
| 1 | 18 s | 1.7 s | 1.4 s |
| 18 | 48 s | 4.3 s | 2.8 s |
| 36 | 88 s | 8.0 s | 4.3 s |

The VV10 part of one benzene SCF iteration is about 5 s (scaled from 0.26 s measured
on water). Nine TDDFT passes would add roughly 25 to 45 s to a 134 s solve. On the
full grid they would add about 8 minutes. Level 0 would be nearly free, at an error
below 0.1 meV.

These are scaled from benchmarks, not measured in Planck.

### If it is built

- **One class,** `prepare_vv10_kernel(...)` with `apply_batch(...)`, about 200 lines.
  It is added to the operator where Coulomb acts, for both spins. Triplets and
  (A − B) skip it.
- **Its own grid,** PySCF level 1 (`pyscf-nwchem-2.13@coarse`), with its AO values.
  The notice goes away.
- **Parallel:** outer points are independent, so there is no reduction across
  threads. Under MPI each rank takes a slice.
- **Gates:** a central difference of Planck's own VV10 matrix on the same grid; PySCF
  with `exclude_nlc = False` and `nlcgrids.level = 1` set after the SCF, which is the
  same grid point for point; level 1 against level 3 on water to 0.01 meV.
- **Mutation:** dropping the term must fail the singlet cases and pass the triplets.
  The term is about 4e-5 Ha, so the tolerance must be 1e-6 Ha or tighter.
- **Care at points where ∇ρ = 0,** where dω/dσ is singular, as `evaluate_vv10` has.

Build it when someone needs excimers or another dispersion-bound excited state, or
with an analytic VV10 Hessian, which needs the same kernel.

## Steps

1. Part A, with its cases.
2. Docs: the VV10 rows of `META_GGA_SCOPE.md`, `TDDFT.md` and `CAPABILITIES.md`.
3. Part B, only on demand.
