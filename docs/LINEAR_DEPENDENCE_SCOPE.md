# Scope: SCF in nearly linearly dependent bases

Scoped 2027-01-01. Open Work section A, item 3. Nothing here is built. When it
lands, rewrite this as the answer to "What does Planck do when the basis is
nearly linearly dependent?". It takes over Finding 2 and step 6 of
`docs/RYDBERG_ORBITALS_SCOPE.md`.

## Short answer

- **The defect:** with a diffuse basis the SCF reaches the right answer and then
  reports failure. Benzene / aug-cc-pVDZ / CAM-B3LYP ran 100 iterations and
  stopped with "did not converge", although the energy was settled at iteration
  11 and the DIIS error was 2e-12.
- **The cause:** convergence tests the change of the AO density matrix. Rounding
  error in it grows as 1/λ_min, the lowest eigenvalue of the overlap. Once that
  noise passes `tol_density` (default 1e-10), the test can never pass.
- **The fix (Part A):** when λ_min < 1e-5, measure the density change in the
  orthonormal basis, S^½ ΔP S^½, where the amplification cancels. Every other run
  stays as it is today. About 40 lines and four cases.
- **Dropping functions (Part B) is a different problem** and stays deferred. It
  is needed only below λ_min = 1e-8, where Planck refuses to start today, and it
  changes the number of orbitals everywhere.

## Measurements

**Planck,** H6 ring / aug-cc-pVDZ, spherical (54 functions), `tol_density` 1e-10,
at most 40 iterations. Shrinking the ring lowers λ_min, so each run takes
seconds.

| Ring side (Å) | λ_min | `hartree-fock` | `planck-dft` (CAM-B3LYP) | largest ΔP at the end | DIIS error |
|---|---|---|---|---|---|
| 1.0 | 2.9e-5 | 10 iterations | 9 | converged | ≤ 4e-12 |
| 0.7 | 6.6e-6 | 10 | 12 | converged | ≤ 8e-13 |
| 0.55 | 6.5e-7 | **fails** | **fails** | 1.8e-9 | ≤ 5e-12 |
| 0.45 | 9.2e-8 | **fails** | **fails** | 2.0e-8 | ≤ 2e-11 |
| benzene | 2.3e-6 | – | **fails** | ~1e-8 | 2e-12 |

So it is not a grid effect: Hartree-Fock has no grid and fails the same way.

**Prototype** (Python, the same rings, RHF with Löwdin orthogonalization and
DIIS): median over the last ten of 45 iterations.

| λ_min | largest ΔP, AO basis | largest ΔP, orthonormal basis | AO value × λ_min |
|---|---|---|---|
| 2.9e-5 | 1.3e-11 | 9.4e-14 | 4e-16 |
| 6.6e-6 | 1.1e-10 | 3.6e-13 | 7e-16 |
| 6.5e-7 | 1.2e-9 | 1.1e-12 | 8e-16 |
| 9.2e-8 | 1.2e-8 | 3.8e-12 | 1.1e-15 |
| 2.9e-8 | 7.1e-8 | 9.0e-12 | 2.1e-15 |

- The AO noise is a few times machine precision divided by λ_min. It crosses the
  default tolerance near λ_min = 1e-5.
- In the orthonormal basis it stays ten times below the default tolerance, down
  to the limit where Planck refuses the basis.

**Dropping the near-dependent combinations** in the same prototype (one to three
functions, thresholds 1e-7 to 1e-5) moved the energy by at most 1.0e-12 Eh. So
the noise does not damage the energy, and dropping functions does not improve it.

## Why the amplification happens

The SCF diagonalizes X F X, with X = S^-½, and builds P = X P' X. P' is the
density in the orthonormal basis. Its rounding error is ordinary. The two factors
of X multiply the error along the near-dependent direction by 1/λ_min. Energies
and properties contract P with matrices that are small along the same direction,
so the error cancels there. Only the convergence test looks at P alone.

## Part A: the convergence test

**Rule.** For λ_min < 1e-5, `delta_density_rms` and `delta_density_max` are those
of S^½ ΔP S^½. Otherwise they are those of ΔP, as now.

**Why a switch, and not the new measure everywhere.** The two differ slightly in
any basis, so runs would stop an iteration earlier or later. That moves the last
digits of most pins. `SCF::is_converged` also records a CASSCF case
(`water_casscf_sa2_sto3g_sad_guess_uphill`) that reaches a different solution
when its reference stops early. The switch leaves every well-conditioned run
bitwise unchanged.

**Why not a tolerance of k · ε / λ_min.** It fits the table, but k also depends on
the basis size: benzene's noise is ten times the H6 line. The orthonormal measure
has no such constant, and `tol_density` keeps its meaning.

**Where**
- `build_orthogonalizer` (`src/scf/scf.cpp`) already has the eigenvalues. Return
  λ_min and S^½ with X when λ_min is below the switch.
- `restricted_iteration_metrics` and `unrestricted_iteration_metrics` take an
  optional S^½. All seven callers, RHF, UHF, ROHF, RKS and UKS, go through these
  two functions.
- The UKS level-shift branch (`src/dft/ks_scf.cpp`) computes its own per-spin
  change and needs the same measure. Make it call the shared function.
- The iteration table prints the measure that is tested. One log line says so and
  gives λ_min.
- The DIIS test keeps its floors (1e-10 in HF, 1e-8 in KS). Near λ_min = 3e-8 the
  prototype's DIIS error reached 5e-10, above the HF floor. Measure Planck's own
  value there before changing anything.

**Gates**

| Case | Checks |
|---|---|
| H6 ring 0.55 Å / aug-cc-pVDZ, RHF | converges at the default tolerance; energy equal to PySCF |
| the same, CAM-B3LYP | the KS loop |
| H6⁺ ring 0.55 Å, UHF and ROHF | the unrestricted metric |
| H6 ring 0.45 Å, RHF | λ_min 9e-8, close to the refusal |

- The full regression suite, with every JSON of a well-conditioned case bitwise
  equal to a run before the change.
- Gradient check: one H6 RHF gradient against PySCF, so that stopping on the new
  measure is shown to be tight enough for derivatives.
- Mutation: using S^-½ in place of S^½ must fail the cases.

## Part B: dropping functions (deferred)

Below λ_min = 1e-8, `build_orthogonalizer` refuses by name. No case in the repo
gets there. The closest known is benzene / aug-cc-pVTZ, Cartesian, at 7.7e-8,
which Part A covers.

| Option | Cost | Judgement |
|---|---|---|
| Canonical orthogonalization: X keeps only eigenvectors above a threshold | fewer orbitals than functions. 57 `working_nbasis()` sites and every place that assumes a square C, across SCF, post-HF, gradients and checkpoints | the standard answer; do it as one `n_mo` on the SCF state |
| Remove whole diffuse shells before the run, chosen by pivoted Cholesky of S | C stays square, so nothing downstream changes | much cheaper; changes the basis, so the energy rises and differs from PySCF's. Measure by how much first |

Start Part B only when a real target is refused. Try the second option first.

## Until Part A lands

Set `tol_density 1.0e-8`. That converges benzene / aug-cc-pVDZ in 12 iterations.
`benzene_camb3lyp_casida_augccpvdz.hfinp` does so, and says why.

## Not in this scope

- SCF failures of the other kind, where the energy itself does not settle (RKS on
  32 waters): `docs/SCF_CONVERGENCE_MEDIUM_SYSTEMS_SCOPE.md`. It is worth
  checking first whether that run is this defect; its log would show a settled
  energy and a small DIIS error.
- Near-dependence in the auxiliary basis of RI, which has its own metric
  factorization.
