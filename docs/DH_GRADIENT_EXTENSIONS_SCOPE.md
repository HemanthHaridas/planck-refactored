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

**Plan: embed, don't widen.** RKS first, then UKS, in one PR.

The pair-coefficient gradient G(p, q) (`build_dh_pair_coefficient_gradient`;
dE_pair = Σ_pq G(p, q) U(p, q) for dC = C U) has rows over the whole orbital
frame it is handed and nonzero columns only where amplitudes live. So the
existing pipeline, run over the full orbital frame with the amplitudes
embedded (zero wherever an index is frozen), already produces most of what
frozen core needs, with no builder resized:

- G gains its frozen rows, and the Eq. 40 right-hand side G_vo − G_ovᵀ then
  covers the frozen-occupied → virtual (and occupied → frozen-virtual)
  rotations;
- the response side (Eq. 41 densities, Lagrangian RHS, Z-vector, Eq. 28
  relaxed density, Eqs. 42–46) runs over whatever frame it is handed;
- the amplitude side (D′, Eq. 47 pair term) is unchanged: its frozen entries
  are zero.

This is PySCF's construction as well (`grad/mp2.py`: a full-space Lagrangian
with zero frozen amplitudes, plus `dco` and `dfv`). It replaces widening each
builder to separate full and active sizes. What is new:

1. **An embedded amplitude source.** A full-frame view of the active PT2
   amplitudes that returns zero for any frozen index, as an adapter over the
   existing canonical tile source (`RMP2T2TileSource`), so the amplitude-
   ownership audit still sees the compact path. With nothing frozen it is the
   identity, and the all-electron path does not use it.
2. **A full-frame PT2 snapshot.** All KS orbitals and energies from
   `calc._info._scf` (lifted to Cartesian AOs in a spherical run, as in step
   1) in place of the active columns `RMP2Result` holds, with the
   active-index map in `OrbitalSpace` (`src/post_hf/orbital_space.h`, shared
   with the MP2 gradient since plan step 1 below).
3. **The frozen–active blocks of the relaxed density, from G.** Settled on
   paper (below): D_fi = D_if = −G_fi / (2(ε_f − ε_i)), placed in the relaxed
   density before the Eq. 41 response, with no extra overlap term.

**The gauge, settled.** For f frozen and i active, both occupied (frozen
virtuals are identical with occupied → virtual).

What the pipeline already does (`src/dft/dh_pt2_gradient.cpp`):
- The pair term inserts the gauge U_oo = U_vv = −½ S^x, U_ov = −S^x_ov,
  U_vo = 0 into dE = G : U (`build_dh_eq47_pair_metric_overlap_density`: W_oo
  = −½ G_oo, W_ia = −G_ov). The vo rotations are carried by Z.
- An occupied–occupied element D_ij of the relaxed density is treated as
  D′_oo is in the all-active theory, i.e. contracted with dF_ij/dx in that
  same −½ S gauge. Its pieces: h^x and G^x through the relaxed AO density
  (Eq. 33), the ε term −½ D_ij(ε_i + ε_j) (Eq. 42 `orbital_oo`), and its
  density response R(D) (the Eq. 41 RHS and the Eq. 42 `response_oo` W
  term). The relaxed density is spin-summed and enters Eq. 33 at unit
  weight, so a symmetric element pair contributes 2 D_fi · dF_fi/dx.

Derivation:
1. The pair term already counts G_fi U^gauge_fi with U^gauge_fi = −½ S^x_fi,
   and G_if = 0 (column f is empty). The true term is G_fi U_fi, so the
   correction is Δ = G_fi (U_fi + ½ S^x_fi).
2. The canonical condition F_fi = 0 to first order, with C(x) = C(1 + U^x)
   and U^x_if = −U^x_fi − S^x_fi:
   F̃_fi + ε_i U_if + ε_f U_fi = 0, so
   U_fi + ½ S^x_fi = [−F̃_fi + ½ S^x_fi (ε_f + ε_i)] / (ε_f − ε_i).
   F̃_fi is the derivative of the MO Fock element apart from the explicit U
   terms: derivative integrals and the density response.
3. In the −½ S gauge the explicit U terms are (Uᵀε + εU)_fi =
   −½ S^x_fi (ε_f + ε_i), so the numerator is exactly −dF_fi/dx|gauge, and
   Δ = −[G_fi / (ε_f − ε_i)] · dF_fi/dx|gauge.
4. That is the form the pipeline gives an oo density element, with no extra
   overlap term. Matching 2 D_fi · dF_fi/dx:

       D_fi = D_if = −G_fi / (2 (ε_f − ε_i)).

   The pipeline then supplies the derivative-integral, overlap (ε) and
   response pieces itself. The pair W keeps its own −½ G_fi gauge part:
   Δ is the correction on top of it, not a replacement.

The Fock-dependent Hylleraas terms add nothing to g_fi: a frozen–active
rotation leaves every active–active Fock element of canonical orbitals
unchanged at first order, (Fκ − κF)_kl = (ε_k − ε_l) κ_kl with κ_kl = 0.

What the derivation assumes, for the checks to confirm: the relaxed density's
unit weight in Eq. 33 (above); G is the scaled PT2 energy's integral part (t̃
carries c_pt2), the same G Eq. 40 uses; and the sign. The frozen-core MP2
gradient writes D_fi = I_fi / (ε_f − ε_i) with a sign-flipped I, which
suggests I ↔ −½ G. The G_fi rotation check (order of work, step 3) and the
gradient FD settle the sign and factor; the FD also fails if any assumption
above is wrong.

**Order of work.**
1. Move `OrbitalSpace` and `relaxed_dm1` into a shared header. Done
   (`src/post_hf/orbital_space.h`): all 36 MP2 gradient, geometry and
   frequency cases give byte-identical full-precision output before and after.
2. The embedded amplitude source and the full-frame snapshot (items 1–2).
3. **Check G_fi on its own:** rotate the KS orbitals by a small κ_fi without
   re-solving the SCF, recompute the frozen-core PT2 energy, and compare the
   finite difference with G_fi. This checks the Lagrangian independently of
   the gradient.
4. D_fi and its overlap term (item 3), then lift the RKS refusal.
5. The RKS gradient gates below, then the UKS driver (same structure per
   spin: `udh_driver.cpp`, `udh_pt2_orbital.cpp`, `udh_relaxed_density.cpp`,
   `udh_overlap_density.cpp`, `udh_two_particle_density.cpp`).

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
