# How does Planck differentiate a frozen-core ROMP2 energy?

Answer, 2026-12-28 (Open Work §1 ROHF chain, step 5). The ROMP2 gradient
(`build_romp2_gradient_intermediates`, `src/post_hf/mp2_gradient.cpp`;
`docs/ROHF_CORRELATION_SCOPE.md` step 2b) now takes `mp2_frozen`: a count of
frozen core orbitals, or an explicit list of MO indices, virtual ones included,
in Cartesian and spherical bases. Geomopt and frequencies follow through
`Opt::run_scf_gradient`, as for the all-electron gradient. It was the last MP2
reference without a frozen-core gradient (RMP2, UMP2 and RI-MP2 have one,
`docs/FROZEN_CORE_MP2_GRADIENT.md`).

## Short answer

The relaxed density gains frozen–active blocks, per spin, in each spin's
semicanonical basis:

    D_fp = (Y − Yᵀ)_fp / (2 (ε_f − ε_p)),    f frozen, p active, both occupied or both virtual.

Y_σ = 2(γ_σ f_σ + n_σ g_σ) + 2 Cᵀ S Imat_σᵀ C is the builder's **full** orbital
Lagrangian, singles included.

- **Why these blocks.** A frozen–active rotation is not free. The semicanonical
  condition f_σ,fp = 0 holds it, and the frozen-core energy is not invariant to
  it. D is that condition's multiplier: it is the block that cancels Y's
  antisymmetric part at (f, p).
- **Where the formula comes from.** D adds 2 D f to Y, whose antisymmetric part
  at (f, p) is 2 D_fp (ε_p − ε_f). It also adds n g[D], whose antisymmetric part
  vanishes inside the occupied or the virtual block.
- **Order.** D's mean-field response enters Y before the ROHF Z-vector
  right-hand side, as for UMP2. Then the Z-vector (`solve_rohf_cphf`) runs
  unchanged.

For canonical UMP2 the formula is the existing `relaxed_dm1` block,
I_fp / (ε_f − ε_p), because the pair-density Lagrangian has no frozen column.

## Why the UMP2 recipe was not enough

ROMP2 adds singles t_ia = f_ia / (ε_i − ε_a), over the **active** orbitals only
(`romp2_kernel`, `rohf_singles`). In an ROHF semicanonical basis f_ov ≠ 0, so
a frozen–active rotation changes f_ia for active i and a. The singles then
contribute to Y's antisymmetric part at frozen–active pairs, through
γ_ia f_af, a term the pair-density Lagrangian alone does not hold.

Measured, the singles' share is far above the reference's noise. Building the
blocks from the pair-density Lagrangian only, the UMP2 recipe, misses the
reference by 1.9e-6 to 6.1e-6 Ha/Bohr on the four fixtures, 200 to 1000 times
the finite differences' floor.

## How it is built

`build_romp2_gradient_intermediates`:

- **The full orbitals per spin.** The ROMP2 result keeps only the active
  orbitals (`make_eris_ump2` copies them out), so the builder rebuilds the full
  semicanonical set with `semicanonicalize_rohf`, the call `romp2_kernel`
  makes. On the UHF route it uses the canonical UHF orbitals. `OrbitalSpace`
  records where each spin's active orbitals sit.
- **Active quantities at full indices.** The active doubles blocks of γ and
  the singles are placed at their full indices. T2 and the pair density stay
  on the active orbitals (`ump2_pair_terms`, unchanged).
- **The frozen–active blocks** (above), then their Fock terms.
- **The ROHF Z-vector** takes its closed and open counts from the full
  occupations, no longer from the result's active counts.

Both refusals are gone: the capability check in `src/scf/capabilities.cpp` and
the builder's own check.

**Found on the way:** the builder's own check could never fire. It compared
the result's active orbital count with itself (`result.mo_coeff_*` holds only
active orbitals). The capability refusal was the only real guard. Run without
it, the old builder failed later with an rhs-size mismatch in
`solve_rohf_cphf`.

## Gates

PySCF has no ROMP2 gradient (`romp2.ROMP2.nuc_grad_method` raises). The
reference is a fourth-order central FD (h = 0.005 Å) of PySCF 2.15.0's
frozen-core ROMP2 energy, `mp.RMP2(rohf, frozen=…)`
(`tests/pyscf/romp2_gradient_references.py`, which now honours `mp2_frozen`).
Planck's frozen-core ROMP2 energies equal PySCF's to every printed digit on
all four fixtures, frozen virtual included, so both differentiate the same
energy.

| Case | Frozen | max \|Planck − FD\| / Ha/Bohr |
|---|---|---|
| `oh_romp2_frozen_gradient_631gd` (OH / 6-31G*) | 1 | 4.9e-9 |
| `water_cation_romp2_frozen_gradient_631g` (C1 water⁺ / Cartesian 6-31G) | 1 | 8.7e-9 |
| `water_cation_romp2_frozen_spherical_gradient_631gd` (spherical 6-31G*) | 1 | 7.7e-9 |
| `ch3_romp2_frozen_virtual_gradient_631gd` (C1 CH3 / 6-31G*) | C 1s and the highest virtual (`0 20`) | 5.5e-9 |

- **Each part is needed.** Without the frozen–active blocks the fixtures miss
  by 1.6e-5 to 4.4e-4 Ha/Bohr. With blocks from the pair-density Lagrangian
  only, as above, they miss by 1.9e-6 to 6.1e-6.
- **The UHF route ties it to a PySCF gate.** The same builder on a UHF
  reference equals the frozen UMP2 gradient, which PySCF gates, to 1.1e-11
  (frozen core) and 3.5e-12 (core plus virtual) (`planck-romp2-gradient`). The
  frozen ROHF Lagrangian is symmetric to 1.9e-10, so the blocks cancel exactly
  the antisymmetric part they should.
- **Nothing else moved.** The ten all-electron ROMP2 cases (energies,
  gradients, geomopt, frequencies) give identical logs and results JSON
  before and after, at one and four threads (`tests/log_gate.py`, `HF=1`,
  `ONLY=romp2`).
- **The reference needed a warm start.** With every displaced SCF started from
  the 1e guess, PySCF's ROHF on the Cartesian C1 water cation / 6-31G landed
  on other states at some x-displacements: the FD broke translational
  invariance by 6.4 Ha/Bohr, while Planck's gradient summed to 4e-19. The
  script now starts each displacement from the reference density, with
  max_cycle 300.
- `oh_romp2_frozen_gradient_rejected_631gd`, the boundary marker for the old
  refusal, is replaced by its positive counterpart,
  `oh_romp2_frozen_gradient_631gd`.

## Not covered

- RI-ROMP2: Planck has no RI-ROMP2 energy.
- A ROMP2 analytic Hessian, frozen-core or not. ROMP2 frequencies stay
  semi-numerical from this gradient.
