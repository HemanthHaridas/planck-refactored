# How does Planck differentiate a frozen-core MP2 energy?

Answer, 2026-12-23 (Open Work closing order 2). The RMP2, UMP2 and RI-MP2 gradients
accept `mp2_frozen`: a count of frozen core orbitals, or an explicit list of orbital
indices, virtual ones included. Cartesian and spherical. Before this, every derivative
workflow with `mp2_frozen` was refused, because the gradient builders treated the MP2
result's orbitals as the whole space (see "Found on the way" in
[SPHERICAL_MP2_GRADIENTS.md](SPHERICAL_MP2_GRADIENTS.md)).

## Short answer

A frozen-core MP2 energy is not invariant to rotations between frozen and active
occupied orbitals, nor between frozen and active virtual ones. So the relaxed density
gains those two blocks. In canonical orbitals the block of the orbital Hessian they
couple through is diagonal, so they need no solve:

    D_fi = I_fi / (ε_f − ε_i),   f frozen, i active, both occupied or both virtual,

with I the orbital Lagrangian over all orbitals. The blocks enter the mean-field
response before the Z-vector right-hand side, exactly as in PySCF's `grad/mp2.py` (dco,
dfv) and `grad/ump2.py`, per spin.

## How it is built

`src/post_hf/mp2_gradient.cpp`:

- **`OrbitalSpace`**: one spin's full SCF orbitals and energies, and where the active
  and frozen occupied and virtual orbitals sit in them.
- **`relaxed_dm1`**: places the active occupied–occupied and virtual–virtual blocks of
  the correlation density, and fills the frozen–active blocks from the Lagrangian.
- **The response runs over the full space**: the orbital Lagrangian, the Z-vector
  (`solve_rhf_cphf` / `solve_uhf_cphf` on all orbitals), the relaxed and
  energy-weighted densities, and the HF density inside the gradient.
  `RMP2Lagrangian` carries the full orbitals (`mo_coeff`, `mo_energy`), and its
  consumers read them from there.
- **T2 and the pair densities** stay on the active orbitals the amplitudes live on.

RI-MP2 runs through the same builders: `use_ri` changes only how the pair density and
the Lagrangian contract, not the response. With nothing frozen, the active indices are
0…nmo−1, the placements are the old corner assignments, and the gradients are
unchanged.

One defect went with the refusal. The HF density in the gradient was built from the
result's occupied orbitals, which under `mp2_frozen` are only the active ones. It now
uses all occupied orbitals.

## Gates

Against PySCF 2.15's analytic `MP2(frozen=…).Gradients()` / `UMP2(...)`
(`tests/pyscf/frozen_mp2_gradient_references.py`). PySCF ≥ 2.15 is needed: earlier
versions' MP2 CPHF stopped early and missed their own energy FD by up to 4e-7. All
fixtures are C1 water or water cation, so every gradient component is independent.

| Case | Frozen | Max \|Planck − PySCF\| / Ha/Bohr |
|---|---|---|
| `water_rmp2_frozen_core_gradient_631g` (RHF, Cartesian 6-31G) | 1 | 6.1e-10 |
| `water_cation_ump2_frozen_core_gradient_631g` (UHF) | 1 | 3.4e-9 |
| `water_rmp2_frozen_core_spherical_gradient_631gd` (spherical 6-31G\*) | 1 | 2.6e-9 |
| `water_rmp2_frozen_core_virtual_gradient_631g` | O 1s and the highest virtual (`0 12`) | 2.3e-10 |

The UMP2 difference is at PySCF's own CPHF floor: its Krylov solver warned that it
stopped at residual 4.5e-9.

**RI-MP2** is gated by finite differences of Planck's own RI-MP2 energy
(`tests/rmp2_gradient_fd.py`), as the RI-MP2 gradients always have been:
`water_ri_rmp2_frozen_core_gradient_631g` and
`water_cation_ri_ump2_frozen_core_gradient_631g`. Use the five-point stencil
(`--points 5`). The default three-point one is 3.5e-7 off even on the dense cases that
match PySCF to 1e-9, so its error is its own O(h²).

**Each block is needed.** Without the frozen–active blocks, the RMP2 and UMP2 cases miss
PySCF by 5.5e-5 and 3.2e-5 Ha/Bohr.

**Nothing else moved.** Ten all-electron RMP2/UMP2 gradient and RI geometry-optimization
cases (Cartesian, spherical, RI) give bitwise-identical gradients, energies and
geometries before and after.

The double-hybrid gradients take frozen core the same way since 2026-12-23
(`docs/DH_GRADIENT_EXTENSIONS_SCOPE.md` step 2): a full-space Lagrangian with
zero frozen amplitudes, plus the frozen–active blocks, there written from the
DH pair-coefficient gradient as D_fi = −G_fi / (2(ε_f − ε_i)).

## Not done

- The frozen-core ROMP2 gradient is done (`docs/ROMP2_FROZEN_CORE_GRADIENT.md`,
  2026-12-28). It takes these blocks from the full Lagrangian rather than
  from I alone, because ROMP2's active-only singles add to them.
