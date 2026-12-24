# What do MP2 and coupled cluster need to accept an ROHF reference?

Scope, opened 2026-11-10. Steps 1–2 (ROMP2 energies) landed 2026-11-29;
2b, 3 and 4 are open. It expires when the work lands; rewrite it then as the
answer. Status lives in `vault/Status/Open Work.md` (priority 6).

## The state

The method table in `src/scf/capabilities.cpp` rejects every ROHF post-HF method except MP2 (ROMP2,
step 2), FCI, FCIQMC, CASSCF and RASSCF, before the SCF. UHF-based MP2 and CC exist. ROHF-based correlation is what most codes default to for open-shell
CCSD(T), because it has far less spin contamination.

## The one constraint that shapes everything

Every CC kernel in Planck assumes a canonical reference, f_ov = 0
(`cc_canonical_fock_only` memory). ROHF orbitals are not canonical for either
spin Fock. The standard route is **semicanonicalization**: diagonalize the
alpha Fock in the alpha occupied and alpha virtual blocks separately (and the
same for beta). Afterwards f_oo and f_vv are diagonal per spin, but **f_ov is
not zero** (the ROHF condition makes only the effective Fock's ov block
vanish). So:

- **ROHF-MP2 (RMP2 in PySCF's sense, "ROHF-MBPT2")**: UMP2 on semicanonical
  orbitals plus the singles term Σ |f_ia|² / (ε_i − ε_a). Small, closed form.
- **ROHF-CCSD**: UCCSD on semicanonical orbitals with f_ov ≠ 0. The hand-
  written and generated kernels drop every f_ov term. They must gain them, or
  a solver that tolerates them must be used.

## Steps

### 1. Semicanonical transform: done

`SCF::semicanonicalize_rohf` (`src/scf/semicanonical.{h,cpp}`), a pure
function of the ROHF C, the stored spin Focks and n_α, n_β, following PySCF
`romp2.semi_canonicalize`. Unit test `planck-semicanonical-rohf`: f_oo and
f_vv diagonal per spin, occupied projectors (so densities and the ROHF
energy) unchanged, columns orthonormal, f_ov the ov block, empty beta
accepted, bad dimensions refused. As planned:

One function next to the ROHF SCF: given ROHF C and the stored spin Focks
(already persisted for the ROHF gradient), return per-spin semicanonical
`C_α`, `C_β`, orbital energies and the `f_ov` blocks, packaged as a
`UHFReference`-shaped object plus f_ov. Unit gate: f_oo, f_vv diagonal per
spin; ROHF energy unchanged from the transformed densities.

### 2. ROHF-MP2 energy: done

`Correlation::romp2_kernel` (`src/post_hf/mp2_ump2.cpp`): the UMP2 doubles
on the semicanonical orbitals, through the same `make_eris_ump2` and kernel
as UHF (the builder now takes its orbitals as arguments), plus the singles
over the active orbitals. Either MP2 keyword on ROHF runs it; non-single-
point runs are refused by name until 2b. `ump2_kernel` refuses ROHF.
Equal to PySCF `mp.RMP2` on ROHF to every printed digit (ROHF energy,
singles, correlation, total) on OH and water⁺ 6-31G\*, Cartesian and
spherical, and with `mp2_frozen 1` (singles ~3 mEh in each). Cases:
`{oh,water_cation}_romp2{,_spherical}_631gd`, `water_cation_romp2_frozen_631gd`,
`oh_romp2_gradient_rejected_631gd`; references `tests/pyscf/romp2_references.py`.
As planned:

UMP2 kernel on the semicanonical reference plus the singles term. Gate
against PySCF `mp.RMP2(mf)` on an ROHF `mf`, which dispatches to
`romp2.ROMP2` (semicanonical, singles included), for OH and water⁺, 6-31G*,
Cartesian and spherical. Not `mp.UMP2(mf)`: that converts the ROHF object
to UHF with the orbitals unchanged, so it neither semicanonicalizes nor adds
the singles, and its number is not ROMP2.

### 2b. ROMP2 analytic gradient

PySCF has no ROMP2 gradient (`romp2.ROMP2.nuc_grad_method` raises
`NotImplementedError`), so the reference is energy finite differences. Use
PySCF's ROMP2 energies at the displaced geometries, so the gate stays
independent of Planck's energy. It needs four pieces; only the last is
fully new:

- **The ROMP2 Lagrangian in the semicanonical basis.** It needs the
  UMP2-style unrelaxed density and pair density from the doubles, plus the
  singles' contribution (t1_ia = f_ia / (ε_i − ε_a), and the f_ov they
  carry). The UMP2 gradient builds the doubles part
  (`src/post_hf/mp2_gradient.cpp`).
- **The response of the semicanonical rotations.** Within each spin's
  occupied and virtual blocks, the semicanonical condition fixes the
  rotation, so its response is the same division by orbital-energy
  differences the canonical UMP2 gradient uses. Degenerate pairs need the
  usual care.
- **AO assembly.** The derivative-integral contraction and the
  energy-weighted density (ROHF's W = Pa·Fa·Pa + Pb·Fb·Pb, plus the
  Lagrangian's relaxed terms) reuse `compute_eri_deriv_dispatch` and the
  UMP2 gradient's AO pair-density path, including the spherical lift.
- **New: the ROHF Z-vector.** It needs the orbital Hessian of the
  effective Roothaan Fock over the three nonredundant ROHF blocks
  (doubly→singly, doubly→virtual, singly→virtual) and a CPHF solve against
  it. Planck has none: `OrbitalHessian` covers RHF and UHF only, and the
  polarizability refuses ROHF for that reason. This operator is also what
  ROHF stability, ROHF SOSCF and the ROHF polarizability need (Open Work,
  nice-to-have), so build it once, with its own gate before the gradient
  uses it:
  - a matrix-free action, checked against central differences of the ROHF
    orbital gradient;
  - the ROHF energy's second derivative along a random rotation.

  **Operator done (2026-12-24):** `OrbitalHessian::rohf`
  (`src/post_hf/orbital_hessian.{h,cpp}`), one rotation of the common
  orbitals for both spins, packed [alpha virtual←occupied | open←closed],
  ½ ∂²E/∂x∂x like the UHF operator, the full spin Focks (off-diagonal
  blocks included) in its Fock part. Gate `planck-rohf-orbital-hessian`
  (C1 H2O⁺ doublet and C1 CH2 triplet, 6-31G): five-point d²E/dt² equals
  2 xᵀAx to ≤ 8.5e-10 relative, five-point dg/dt equals 2 A x to
  ≤ 1.1e-12, A symmetric, the reference stationary in this
  parameterization (max|g| 5e-13), and on a closed shell it equals the UHF
  operator on [x, x] to 7e-16. No (A − B) yet (`apply_pair` gives NaN).
  **Z-vector done (2026-12-24):** `solve_rohf_cphf`
  (`src/post_hf/uhf_response.{h,cpp}`), A z = −rhs by the UHF solve's
  preconditioned GMRES at 1e-10, in the operator's packing. Equal to the
  dense solve of the materialized A to ≤ 4.4e-11 relative on both fixtures;
  a wrong-size rhs is refused.

  **Lagrangian and gradient intermediates done (2026-12-24):**
  `build_romp2_gradient_intermediates` (`src/post_hf/mp2_gradient.cpp`).
  Every one-particle term (doubles γ¹, singles, Z-vector, HF) is
  Σ_σ tr(F_σ Γ_σ), so per spin its orbital Lagrangian is
  Y_σ = 2(γ_σ f_σ + n_σ g_σ[Γ]) with the full semicanonical f_σ (f_ov
  included), plus 2 Cᵀ S Imat_σᵀ C from the pair density. Σ_σ Y_σ in the
  common ROHF basis: its antisymmetric part is the `solve_rohf_cphf`
  right-hand side, its symmetric part the overlap term. The semicanonical
  rotations need no response (the functional is invariant within each
  spin's occupied and virtual spaces). The UMP2 builder was split into its
  pair-density half (`ump2_pair_terms`) and its derivative-integral half
  (`ump2_density_gradient`), which both builders call; the 15 UMP2
  gradient, geomopt and frequency cases are unchanged. Gate
  `planck-romp2-gradient` (C1 H2O⁺ / 6-31G): on a UHF reference the same
  builder equals the UMP2 builder to 1.5e-11 Ha/Bohr; on ROHF the analytic
  ROMP2 gradient equals five-point FD of Planck's ROMP2 energy to
  1.0e-10 Ha/Bohr on all nine components; Y − Yᵀ ≤ 1.8e-10. The UMP2
  builder could move onto the Lagrangian route once it carries the
  frozen–active blocks. Next: `compute_romp2_gradient` in the driver, the
  capability row, and the PySCF-energy FD regression cases (Cartesian,
  then spherical 6-31G*).

Gates:
- Planck's analytic gradient against central differences of PySCF ROMP2
  energies, ≤ 1e-7 Ha/Bohr. Use a C1 open-shell fixture (a distorted
  water⁺ or CH3, not OH or C2v water⁺, whose symmetry leaves too few
  independent components to separate terms), Cartesian then spherical
  6-31G*.
- Frozen core refused by name until its frozen–active relaxation block
  exists, as for UMP2.
- Geometry optimization and frequencies then follow through
  `Opt::run_scf_gradient`, gated as the ROHF SCF ones were. That lifts the
  ROHF-MP2 refusal in `validate_method_support` (`src/scf/capabilities.cpp`).

### 3. ROHF-CCSD

The determinant-space engine (`solve_determinant_cc`) works from a
Hamiltonian, not from Fock blocks, so it may already handle a non-canonical
reference: check before writing kernels. If it does, ROHF-CCSD (small
systems) is a reference-building change plus a gate against PySCF
`cc.UCCSD(rohf_mf)`. A tensor-backend ROHF-CCSD needs the f_ov terms in the
residuals; for the generated route that is a ccgen change (the generator
currently assumes canonical), and it is the larger task. Scope it after the
determinant-space result.

### 4. ROHF-CCSD(T)

Open-shell (T) exists: the UHF (T) (`docs/CCSD_T_SCOPE.md`) is generated
per spin block. Semicanonical (T) needs the f_ov-dependent terms too:
generate with `canonical_fock=False`. That is the same generator change as
the tensor ROHF-CCSD in step 3.

## Not in this scope

ROHF stability, SOSCF and PCM (nice-to-have in Open Work). Step 2b builds
the ROHF orbital Hessian they need, but wiring them up is not part of this
scope. ROHF-CC gradients are out of scope too.
