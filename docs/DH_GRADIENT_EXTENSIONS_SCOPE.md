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

## 2. Frozen-core PT2 in the gradient

The UKS branch refuses `mp2_frozen`. **The RKS branch does not check it**:
verify first whether `calculation gradient` + a DH functional +
`mp2_frozen` is refused somewhere downstream, or silently differentiates an
all-electron Lagrangian against a frozen-core energy. If the latter, refuse
it by name with a regression case immediately; that is a correctness fix, not
part of the feature.

The feature: frozen core adds the core–active orbital-rotation block to the
Lagrangian and Z-vector (the standard frozen-core MP2 gradient term, a
Fock-weighted coupling between frozen and active occupied orbitals). The MP2
gradient has it since 2026-12-23 (`relaxed_dm1` in `src/post_hf/mp2_gradient.cpp`,
gated against PySCF `mp.MP2(frozen=…).Gradients()`;
[FROZEN_CORE_MP2_GRADIENT.md](FROZEN_CORE_MP2_GRADIENT.md)). What is left is
reusing the block in the DH Lagrangian and lifting the DH refusal.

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
