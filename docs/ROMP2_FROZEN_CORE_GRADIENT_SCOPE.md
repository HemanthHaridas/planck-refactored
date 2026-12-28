# Scope: the frozen-core ROMP2 gradient

Open Work §1 ROHF chain, step 5. Status: scoped 2026-12-28, not started.

The all-electron ROMP2 gradient (`build_romp2_gradient_intermediates`,
`src/post_hf/mp2_gradient.cpp`; `docs/ROHF_CORRELATION_SCOPE.md` step 2b) refuses
frozen orbitals twice:
- in the builder itself, which checks that the result spans every MO;
- before the SCF, in `src/scf/capabilities.cpp`, gated by
  `oh_romp2_frozen_gradient_rejected_631gd`.

The ROMP2 energy already takes `mp2_frozen`. The frozen-core RMP2, UMP2 and
RI-MP2 gradients exist (`docs/FROZEN_CORE_MP2_GRADIENT.md`), so this is the last
MP2 reference without one.

## What makes it more than the UMP2 recipe

A frozen-core MP2 energy is not invariant to rotations between frozen and active
orbitals, so the relaxed density gains frozen–active blocks. The UMP2 gradient
fills them from the pair-density Lagrangian alone (`relaxed_dm1`):

    D_fi = I_fi / (ε_f − ε_i).

That is enough in canonical orbitals, where f is diagonal. ROMP2 differs in two
ways:

1. **Its orbitals are semicanonical per spin.** `semicanonicalize_rohf`
   diagonalizes each spin's occupied and virtual blocks of f_σ separately. In
   the α spin the occupied block mixes closed and open shells. So "frozen" means
   the lowest semicanonical orbitals of each spin, which are different orbitals
   for α and β. The constraint that holds the frozen–active blocks in place is
   f_σ,fi = 0 in each spin's semicanonical basis. It is diagonal there, which is
   why D_fi needs no solve, exactly as for UMP2, but it is per spin.
2. **The singles.** ROMP2 adds t_ia = f_ia / (ε_i − ε_a) over the *active*
   orbitals only: `romp2_kernel` calls `rohf_singles(…, dims.active_a, …)`. A
   frozen–active rotation changes f_ia for active i and a, because
   f_σ,af ≠ 0 in an ROHF semicanonical basis (f_ov ≠ 0). So the singles add their
   own frozen–active terms. In the builder these sit in the full Lagrangian
   Y_σ = 2(γ_σ f_σ + n_σ g_σ) + 2 Cᵀ S Imat_σᵀ C, through γ_ia = t_ia times
   f_σ,af. The frozen–active blocks must therefore come from the
   antisymmetric part of the **full** Y_σ at the frozen–active positions, not
   from Imat alone. Copying `relaxed_dm1` would drop the singles' part.

The DH frozen-core gradient already writes the same blocks from a full
pair-coefficient gradient, D_fi = −G_fi / (2(ε_f − ε_i))
(`docs/DH_GRADIENT_EXTENSIONS_SCOPE.md` step 2). That is the form to follow. Its
sign and factor in this builder's Y convention are to be fixed by the gates
below, not by re-deriving them a third time.

## Steps

1. **Check the energy first.** Planck's frozen-core ROMP2 energy against PySCF
   `mp.RMP2(rohf_mf, frozen=…)` (`romp2.ROMP2`), with a frozen core and with a
   frozen virtual. Completion records the frozen-core energy as equal to PySCF.
   Confirm it also holds for the singles with frozen virtuals: PySCF's ROMP2
   singles must honour `frozen` the same way `rohf_singles` does, or the
   gradient's reference is a different energy.
2. **Generalize the builder to an active subspace inside the full space.** Per
   spin, an `OrbitalSpace` on the semicanonical orbitals (`result.mo_coeff_*`,
   `result.mo_energy_*`, `result.active_mo_*`):
   - place the active doubles blocks of γ (`dooa`, `dvva`, …) at their full
     indices, where `topLeftCorner` assumes every orbital is active today;
   - compute the singles' t over the active block of f_σ;
   - keep the full-space Lagrangian, Z-vector and densities as they are.
   `ump2_pair_terms` already runs on the active orbitals; the frozen UMP2
   gradient uses it that way.
3. **The frozen–active blocks.** Per spin, from the antisymmetric part of the
   full Y_σ at (frozen, active) and (frozen virtual, active virtual), divided by
   the semicanonical gap. Add them to γ_σ, run `add_fock_terms` on them, so
   their mean-field response enters Y, and only then form the Z-vector
   right-hand side. This is the UMP2 order: "the blocks enter the mean-field
   response before the Z-vector right-hand side".
4. **Lift the refusals.** Remove the builder's check and the
   `src/scf/capabilities.cpp` refusal. `oh_romp2_frozen_gradient_rejected_631gd`
   becomes a positive gate. Geomopt and frequencies follow through
   `Opt::run_scf_gradient`, as the all-electron ROMP2 gradient does.

## Gates

PySCF has no ROMP2 gradient (`romp2.ROMP2.nuc_grad_method` raises). The
all-electron gate is a fourth-order central FD of PySCF's ROMP2 energy
(`tests/pyscf/romp2_gradient_references.py`). That script gains a `frozen=`
argument for these fixtures:

| Fixture | Frozen | Why |
|---|---|---|
| OH / 6-31G* (the rejected case's input) | 1 | the existing boundary marker turns positive |
| C1 water⁺ / 6-31G | 1 | every component independent |
| C1 water⁺ / spherical 6-31G* | 1 | the spherical lift |
| C1 CH3 / 6-31G* | 1s core and the highest virtual | frozen virtuals |

- **Expected agreement** is about 1e-8 Ha/Bohr, the FD's own floor; measure it
  by halving the step, as for the ROHF Hessian.
- **Each block, and the singles inside it, must be needed.** Run the
  measurement twice: without the frozen–active blocks, and with blocks built
  from Imat only, as UMP2 builds them. Both must miss the reference, the second
  by the singles' share. That is the check that step 3 used the full Y_σ.
- **Mutation:** flipping the sign of the blocks must fail every frozen gate.
- **Nothing else moves:** the all-electron ROMP2 gradient, geomopt and
  frequency cases stay bitwise identical (`tests/log_gate.py`, `HF=1`,
  `ONLY=romp2`). With nothing frozen the active indices are 0…nmo−1 and the
  placements reduce to today's corner assignments.
- **The UHF route:** the builder also runs on a UHF reference as a check, with
  no singles, equal to the UMP2 gradient. With frozen core that check must
  still equal the frozen UMP2 gradient (to 1e-11, as today all-electron), which
  ties the new blocks to the PySCF-gated UMP2 ones.

## Size

One builder (`build_romp2_gradient_intermediates`), about 80–120 lines, plus
the reference script's `frozen=` path and five cases. No new solver: the
frozen–active blocks are diagonal in the semicanonical basis, and the ROHF
Z-vector (`solve_rohf_cphf`) is unchanged.

## Not in scope

- RI-ROMP2: Planck has no RI-ROMP2 energy.
- A frozen-core ROMP2 analytic Hessian. ROMP2 frequencies stay semi-numerical
  from the gradient.
