# How does Planck solve TDDFT?

Answered 2027-01-01. This replaces `RS_TDDFT.md` (range separation, 2026-10-16)
and `TDDFT_MATRIX_FREE_SCOPE.md`. Status lives in `vault/Status/`.

## Short answer

- **Matrix-free.** Planck never stores A, B or an integral tensor. It applies
  (A + B) and (A − B) to a few trial vectors at a time and grows a small subspace
  until the lowest roots converge. Memory grows as nb² per vector, not nb⁴.
- **One solver for TDA and Casida,** RKS singlets and triplets and UKS
  spin-conserving roots, in `src/dft/response_eigensolver.cpp`.
- **The same operator as the rest of the KS response.** Stability and the
  polarizability use it too, so TDDFT cannot disagree with them, or with the SCF,
  about the exchange or the XC kernel.
- **Supported:** LDA, GGA, meta-GGA, global and range-separated (erf) hybrids,
  Cartesian and spherical bases, ECPs, RI-JK, symmetry, OpenMP and MPI.
  **Refused by name:** VV10 functionals, double hybrids, PCM, and Yukawa or
  Gaussian screening.
- **Checked against PySCF** to 1.1e-9 Ha in diffuse bases, on the same grid.
- **Benzene / aug-cc-pVDZ / CAM-B3LYP, 10 roots,** takes 134 s and 2.3 GB on an
  8 GB laptop. The dense solver it replaced would have needed 28 GB. PySCF has not
  confirmed those roots yet.

## The response problem

```
A(ia,jb) = (e_a - e_i) d_ij d_ab + c_J (ia|jb) + f_xc(ia,jb) - sum_k c_k (ij|ab)_k
B(ia,jb) =                         c_J (ia|bj) + f_xc(ia,jb) - sum_k c_k (ib|ja)_k
```

Planck works with the two combinations, each as a Fock build on a trial density:

| | Trial density from x | Terms |
|---|---|---|
| (A + B) x | M + Mᵀ, symmetric | orbital gaps, Coulomb, f_xc, exchange |
| (A − B) x | M − Mᵀ, antisymmetric | orbital gaps, exchange |

with M = C_v x C_oᵀ. Coulomb and f_xc act on the density, which an antisymmetric
M − Mᵀ does not have. For a functional without exact exchange (A − B) is
therefore just the gaps.

**Exact exchange** has at most two terms:

| Term | Coefficient | Integrals |
|---|---|---|
| full range | `fock_exchange_coefficient()` (libxc `XC_HYB_FOCK`) | Coulomb |
| short range | `short_range_exchange_coefficient()` (libxc `XC_HYB_ERF_SR`) | erfc, a second integral pass |

The SCF reads the same two accessors.

**The XC kernel** is libxc's analytic second derivative, applied to the trial
densities on the grid. It is not a finite difference of V_xc: that broke on
wPBEh, which is discontinuous at s = 1 (`docs/WPBEH_S_SCALING_SCOPE.md`). For a
range-separated functional the kernel already contains the screened DFT exchange,
so nothing is added for it.

## The solver

V is an orthonormal basis of trial vectors. P = (A + B)V and M = (A − B)V are
kept. One operator call extends both.

| | TDA | Casida |
|---|---|---|
| Reduced problem | ½(VᵀP + VᵀM) c = ω c | M⁻^½ M⁺ M⁻^½ f = ω² f, with M⁺ = VᵀP and M⁻ = VᵀM |
| Residual | AX − ωX | AX + BY − ωX and BX + AY + ωY |
| Correction | r / (Δ − ω) | the same, and r_Y / (Δ + ω) |
| New vectors per root | 1 | up to 2 |

`solve_response_problem` solves the reduced problem, by full diagonalization.

- **Start vectors:** unit vectors on the lowest orbital gaps, for the n roots
  requested plus 4 to 8 guard roots, and every gap within 1e-3 Ha of the last.
- **Guard roots are followed,** to a residual of 1e-3. Without them a test with two
  symmetry blocks gave a lowest root 1 eV too high. Without the degeneracy rule
  another test missed the lowest root.
- **Small spaces:** up to 8 times the tracked roots, V is the whole space and one
  pass is exact.
- **Convergence:** residual ≤ 1e-6 per requested root. The energy error is its
  square.
- **Restart** at 30 vectors per tracked root. P and M are rotated with V, so a
  restart costs no operator call.
- **Failures are errors,** never roots: an unconverged root, or a non-finite
  product.
- **An unstable reference is a warning** (decided 2027-01-01). Roots with ω² < 0
  are left out, and the message names `stability_check`. The test is a negative
  eigenvalue of VᵀP below −1e-5, which proves the instability. Its absence proves
  nothing.

**Ordering.** The operator packs amplitudes with the virtual index slowest
(`RotationBlock`). The analysis of the roots has the occupied index slowest. They
are converted once, in `solve_matrix_free`.

**Memory per pass.** The trial densities on the grid and the partial Fock sums may
each use 512 MB. That sets how many vectors one pass takes.

## Where it lives

| Piece | File |
|---|---|
| The workflow, dipoles, strengths | `src/dft/tddft.cpp` |
| The eigensolver, no DFT in it | `src/dft/response_eigensolver.cpp` |
| The operator for one reference | `build_spin_conserving_ks_hessian`, `src/dft/ks_response.cpp` |
| (A ± B) products | `build_uks_orbital_hessian_spin_pair_op`, `src/dft/ks_orbital_hessian.cpp` |
| f_xc on trial densities | `UKSXCKernel::apply_batch`, `src/dft/analytic_hessian.cpp` |
| J and K of many densities | `fused_fock_build`, `src/integrals/fused_fock.h` |
| The report, UV-Vis spectrum | `src/dft/report.cpp` |
| What is refused | `src/dft/capabilities.cpp` |

## What made it fast

Water, CAM-B3LYP Casida, 4 roots, spherical, 4 threads, default grid, on a laptop:

| | aug-cc-pVDZ | aug-cc-pVTZ |
|---|---|---|
| Excitations | 180 | 435 |
| Iterations, operator products | 7, 78 | 8, 82 |
| First matrix-free version | 4.0 s | 108 s |
| Fast digestion for antisymmetric densities | 2.4 s | 51 s |
| One spin for a closed shell | 1.9 s | 28 s |
| Interleaved densities | 1.3 s | 7.2 s |

In aug-cc-pVDZ the peak is 0.42 GB. The dense solver took 0.94 GB. PySCF used 180
products for the same roots.

All three changes are about digestion, which is adding an integral into the Fock
matrices. The integrals were never the cost: 3 % of the time in the first
version and 9 % in benzene.

1. **Antisymmetric densities.** One such density used to send the whole pass down
   the slow per-component loop, 97 % of the time in aug-cc-pVTZ. The fast loop
   needed two changes: the final merge is ½(W − Wᵀ), and two of the four exchange
   writes go to a transposed element, where the sign flips.
2. **Closed shells.** β exchange equals α exchange up to a sign, +1 for singlets
   and −1 for triplets. Only α is built. Triplets skip Coulomb.
3. **Interleaving.** Each density was its own matrix, so an integral meeting 36 of
   them was 36 cache misses per write. One matrix element of every density is now
   stored side by side. Time per integral and density, in a stand-alone loop:

   | Densities | Separate | Side by side |
   |---|---|---|
   | 2 | 1.6 ns | 2.0 ns |
   | 4 | 1.4 ns | 1.0 ns |
   | 16 | 11.6 ns | 0.9 ns |
   | 72 | 14.6 ns | 0.6 ns |

**Benzene / aug-cc-pVDZ,** CAM-B3LYP Casida, 10 roots, `grid normal`, 3,591
excitations:

| | Separate | Side by side |
|---|---|---|
| Solve, 9 iterations and 222 products | 967 s | 134 s |
| Whole run | 17.6 min | 3.7 min |
| Peak memory | 1.8 GB | 2.3 GB |

The roots are the same to 7e-15 Ha. The bright E₁ᵤ pair is at 0.257738 and
0.257739 Ha, strength 0.6171 each.

**These help others.** Every block response solve uses the same batch:
frequencies, Raman and polarizabilities. RKS stability gains nothing (0.29 s per
product in aug-cc-pVTZ before and after the second change), because it applies one
vector at a time.

## Validation

**Against the dense solver,** before it was deleted: all 21 TDDFT inputs, 1 to 10
roots each, TDA and Casida, both spins for a closed shell. Energies agreed to
4.2e-13 Ha, nondegenerate vectors to 1.6e-13, and no root was missed.

**Against PySCF 2.15.0,** on its own grid, which Planck's default reproduces point
for point (`tests/pyscf/tddft_references.py`), largest difference over 4 roots:

| Case | Energy (Ha) | Strength |
|---|---|---|
| water / aug-cc-pVDZ CAM-B3LYP Casida, symmetry off and on | 3.3e-10 | 4.9e-7 |
| the same, TDA | 3.8e-10 | 3.5e-7 |
| water / aug-cc-pVDZ ωB97X triplets | 4.8e-10 | – |
| water⁺ / aug-cc-pVDZ UKS B3LYP | 1.1e-9 | 3.8e-7 |
| water / 6-31G\* B3LYP, RI-JK | 1.2e-10 | 4.2e-7 |
| water / 6-31G\* CAM-B3LYP, RI-JK | 1.1e-9 | 2.2e-7 |

**Threads and ranks:** the roots agree to 1e-10 Ha between 1 and 4 threads, and to
every printed digit between serial and 2 or 3 MPI ranks.

**Older cases** compare on different grids, so they agree less closely: within
4e-4 eV for HSE06, CAM-B3LYP and ωB97X in STO-3G
(`tests/pyscf/rs_tddft_references.py`). Dropping the short-range term moves HSE06
root 1 from 11.85 to 15.03 eV, so they do see it.

**What catches a wrong (A − B).** With its exchange sign flipped, all six hybrid
Casida cases tried fail and the PBE ones pass. That check found that
`water_triplet_uks_tddft_b3lyp_sto3g` tested no excitation energy. It is pinned to
PySCF now.

**The eigensolver** has its own test, `planck-response-eigensolver`, against full
diagonalization: restarts, two symmetry blocks, degenerate roots, equal gaps, an
unstable reference, and the failures. Most molecules in the suite are too small
to make it iterate.

## Ruled out, and defects fixed

- **A second exchange build on M itself,** split into both halves afterwards. It
  halves the densities and doubles the writes for each, so it gains nothing.
- **Keeping the dense solver as a reference.** It was a second path for the same
  physics. Small molecules are solved exactly by the new one.
- **Global-hybrid Casida was wrong until 2026-10.** B's exchange read `(ia|bj)`
  instead of `(ib|ja)`, an error of up to 7.5 meV. TDA was right and every TDDFT
  case was PBE, so nothing noticed. No code indexes B any more.
- **Under MPI every rank printed the root table** and wrote the UV-Vis file. Only
  rank 0 does, since 2027-01-01.

## Open

- **Benzene is not pinned.** PySCF pushed the 8 GB laptop into swap and was
  stopped. Run `tests/pyscf/tddft_references.py` on
  `tests/inputs/regression/tddft/benzene_camb3lyp_casida_augccpvdz.hfinp` on a
  larger machine.
- **VV10** has no response kernel (Open Work section H).
- **PCM** needs the solvent term of the orbital Hessian (section F). TDDFT will get
  it from the operator.
- **Not planned here:** excited-state gradients, natural transition orbitals,
  spin-flip and damped response.
