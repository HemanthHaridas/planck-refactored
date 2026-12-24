# What does the double-hybrid gradient need to run on production inputs?

Scope, opened 2026-11-10. Step 1 (spherical) landed 2026-12-23 and is
written below as its answer; steps 2 and 3 are not built. The scope expires
when they land; rewrite it then as the answer. Status lives in
`vault/Status/Open Work.md` (priority 9). Architecture is answered in
`docs/DH_IMPLEMENTATION.md` (follow its §9 extension rules) and
`docs/UDH_GRADIENT_ONE_ARCHITECTURE.md`.

## Why it matters

A production DH geometry is B2PLYP-D3 or similar in a spherical triple-zeta
basis with frozen core, usually with RI. Planck's DH gradient runs only
Cartesian, all-electron, conventional (non-RI) PT2, and is qualified on
STO-3G/6-31G fixtures. Three gaps, in order.

## 1. Spherical basis: done, RKS and UKS

**How.** Every DH gradient term already runs on Cartesian AOs: the grid
(XC-II terms, f_xc response), the direct J/K response on Cartesian shell
pairs, and the Eq. 33 derivative integrals. So a spherical run lifts its MO
coefficients and KS densities to Cartesian once, at the gradient boundary
(`compute_analytic_dh_gradient`, `build_udh_gradient_correction`), and the
PT2 gradient then runs unchanged in Cartesian AOs with n_MO < n_AO:

- C_cart = Tᵀ C (`mos_to_cartesian`) and P_cart = Tᵀ P T (`to_cartesian`).
- MO-space quantities are invariant, C_cartᵀ X_cart C_cart = Cᵀ X_sph C, and
  every AO quantity the PT2 part builds (relaxed density, overlap density,
  pair density, Γ factors) is a product of C columns, so building it from
  C_cart is the exact lift Tᵀ M T. The DH internals never read `_overlap`,
  `_hcore` or an inverse, which is what makes this safe; MP2 could not do
  the same because its Lagrangian reads the working-basis overlap and CPHF.
- UKS validates C against S, so it takes the true Cartesian overlap:
  S_sph = T S_cart Tᵀ, hence C_cartᵀ S_cart C_cart = Cᵀ S_sph C = 1.
- Two objects stay in the working basis: the MO ERI blocks, read from the
  stored working-basis AO tensor (`ensure_eri`) with the working C, and the
  UKS energy contract (U0), a working-basis MO check.
- In a Cartesian basis T is the identity, so the Cartesian path is unchanged.

What changed besides the lift: the three Eq. 33 entries
(`src/dft/dh_integrals.cpp`) tested `basis_type == cartesian` where they
needed Cartesian AO matrices (their dimension checks remain); the UKS U1 AO
adapter and the UKS driver separated n_AO from n_MO; U0 and the UKS driver
dropped their Cartesian-only clauses; the `spherical_gradient` column of
`FUNCTIONAL_SUPPORT` admits global double hybrids.

**Gates** (analytic against a fourth-order energy FD, `tests/dft_gradient_fd.py`
at δ = 1e-3 and 2e-3 Bohr; PySCF has no DH gradient reference), then pinned:

| Case | Reference, basis, grid | max \|analytic − FD\| (Ha/Bohr) |
|---|---|---|
| `h2o2_rks_b2plyp_gradient_spherical_631gd` | RKS, C1 H2O2, 6-31G\*, default grid | 6.1e-10 |
| `ch3_radical_uks_b2plyp_v4_gradient_spherical_631gd` | UKS, C1 CH3, 6-31G\*, V4/135 | 8.2e-10 |

The refusal case `water_rks_b2plyp_gradient_spherical_rejected` is retired.
Geometry optimization and frequencies reuse the same per-geometry gradient
runner and are not separately gated.

## 2. Frozen-core PT2 in the gradient (design, not built)

**Today.** Both DH gradients refuse `mp2_frozen` before the SCF
(`validate_dh_gradient_pt2_options`, `src/dft/capabilities.cpp`; gated by
`water_rks_b2plyp_frozen_gradient_rejected_sto3g`). The refusal is a
correctness fix, not policy: before it, the RKS frozen-core gradient missed its
own energy FD by 6.2e-5 Ha/Bohr on water / STO-3G B2PLYP, silently. The DH
code has no frozen-core handling at all. It treats the PT2 result's orbitals as
the whole space, and under `mp2_frozen` `RMP2Result::mo_coeff` / `mo_energy`
hold only the active columns (`active_mo` lists them). So the Z-vector, the
relaxed and energy-weighted densities and the reference part of the
two-particle density would all miss the frozen orbitals' share.

**What a frozen-core PT2 energy needs.** It is not invariant to rotations
between frozen and active occupied orbitals, nor between frozen and active
virtual ones. So the relaxed density gains those two blocks, as in the
frozen-core MP2 gradient ([FROZEN_CORE_MP2_GRADIENT.md](FROZEN_CORE_MP2_GRADIENT.md)):

    D_fi = I_fi / (ε_f − ε_i),   f frozen, i active, both occupied or both virtual,

with I the orbital Lagrangian over all orbitals. No solve: these rotations
leave the KS density unchanged (occupied–occupied or virtual–virtual), so the
only coupling is the canonical condition F_fi = 0, and in canonical KS
orbitals that block of the orbital Hessian is ε_f − ε_i. The blocks then act
through the response before the Z-vector right-hand side: their density
change moves F_ai. For a double hybrid that response is the KS one,
J − ½ c_x K + f_xc (the `DHEq41ResponseOperator` the Z-vector already uses),
where MP2 has HF's J − ½ K. Frozen virtuals (`mp2_frozen` as an orbital list)
come with the same mechanism, as in MP2.

**Plan.** RKS first, then UKS, in one PR.

1. **One orbital-space type, shared.** `OrbitalSpace` and `relaxed_dm1` live
   file-local in `src/post_hf/mp2_gradient.cpp`. Move them to a header both
   gradients include, rather than writing a DH copy. `OrbitalSpace` holds one
   spin's full KS orbitals and energies and the full indices of the active and
   frozen occupied and virtual orbitals.
2. **Carry the full space through the Lagrangian.** The response-side pieces
   run over all orbitals: the Eq. 41 response densities, the Lagrangian RHS,
   the Z-vector (nocc_full × nvirt_full), the relaxed difference density
   (Eq. 28), the energy-weighted densities (Eqs. 42–45) and the separable
   reference part of Eq. 46. The amplitude-side pieces stay on the active
   orbitals the amplitudes live on: T2, the pair densities, the Eq. 40
   amplitude RHS and the Eq. 47 pair term. The full KS orbitals come from
   `calc._info._scf` (lifted to Cartesian AOs in a spherical run, as in step
   1). The active blocks are placed into full-space matrices through the
   `OrbitalSpace` indices.
3. **I over all orbitals.** The pair-coefficient gradient (dE_pair/dC,
   `build_dh_pair_coefficient_gradient`) already has full-height rows, but only
   over the orbital frame it is handed. Build it in the full frame with the
   active amplitudes, and read I_fi from it in the convention `relaxed_dm1`
   expects. This is the step with the most risk: the sign and factor
   conventions of the paper-gauge blocks (Eqs. 40, 47) must match the
   Lagrangian `relaxed_dm1` was written for, so derive I_fi once and check it
   term by term before wiring it in.
4. **Add the frozen–active blocks and lift the refusal**, RKS then UKS (the
   UKS driver has the same structure per spin: `udh_driver.cpp`,
   `udh_pt2_orbital.cpp`, `udh_relaxed_density.cpp`, `udh_overlap_density.cpp`,
   `udh_two_particle_density.cpp`).

**Gates.** PySCF has no valid DH gradient reference, so each fixture is gated
against a fourth-order FD of Planck's own frozen-core DH energy
(`tests/dft_gradient_fd.py`), then pinned:

- RKS B2PLYP, C1 water or H2O2, frozen O 1s: Cartesian 6-31G, then spherical
  6-31G\*;
- UKS B2PLYP, C1 CH3 radical, frozen C 1s, V4 grid (stability-checked
  reference, as the step-1 fixtures);
- one frozen-virtual case (an orbital list with the highest virtual);
- **each block needed:** without the frozen–active blocks the FD miss
  reappears (6.2e-5 Ha/Bohr on the old RKS check);
- **nothing else moves:** with nothing frozen the active indices are 0…nmo−1
  and the placements are the identity, so every all-electron DH case gives a
  bitwise-identical gradient. Check that on the existing DH gradient cases
  before and after, not only against their tolerances.

The refusal case becomes a positive case or is retired, and the RI and
level-shift refusals in `validate_dh_gradient_pt2_options` stay.

## 3. RI-DH (O9)

A separate energy backend, the only route that drops the conventional AO
ERI tensor (the remaining N⁴ object), and the home of the UKS amplitude tile
source. RI-MP2 energies and gradients already exist
(`ri_mp2_gradient` memory; validate by FD, PySCF has no DF-MP2 gradient).
Scope it on its own once 1 and 2 land; it is the largest of the three.

## Also: larger-basis qualification

Done 2026-12-23. `ch3_radical_uks_b2plyp_v4_gradient_spherical_ccpvdz`
(C1 CH3, B2PLYP / cc-pVDZ spherical, V4 grid; stable UKS reference,
λ_min +0.215) matches a fourth-order energy FD to 7.1e-10 Ha/Bohr. Pinned,
`extended` (38 s).

## Not in this scope

Range-separated, solvent, SCS/DOS, meta-GGA and TDDFT double hybrids
(nice-to-have in Open Work; each needs its own stationary functional).
