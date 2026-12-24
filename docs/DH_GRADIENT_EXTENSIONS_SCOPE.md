# What does the double-hybrid gradient need to run on production inputs?

Scope, opened 2026-11-10. Steps 1 (spherical) and 2 (frozen core) landed
2026-12-23 and are written below as their answers; step 3 (RI-DH) is not built.
The scope expires when it lands; rewrite it then as the answer. Status lives in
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

## 2. Frozen-core PT2 in the gradient: done, RKS and UKS

Landed 2026-12-23. `mp2_frozen` (a core count, or an orbital list with frozen
virtuals) now runs in both DH gradients, Cartesian and spherical. Before it the
gradients refused frozen core, and before that refusal the RKS frozen-core
gradient silently missed its own energy FD by 6.2e-5 Ha/Bohr (water / STO-3G
B2PLYP): the DH code treated the PT2 result's orbitals as the whole space, and
under `mp2_frozen` those are only the active ones.

**What a frozen-core PT2 energy needs.** It is not invariant to rotations
between frozen and active occupied orbitals, nor between frozen and active
virtual ones, so the relaxed density gains those two blocks, as in the
frozen-core MP2 gradient ([FROZEN_CORE_MP2_GRADIENT.md](FROZEN_CORE_MP2_GRADIENT.md)).
No solve is needed: these rotations leave the KS density unchanged, so the only
coupling is the canonical condition F_fi = 0, whose orbital-Hessian block is
ε_f − ε_i in canonical KS orbitals. The blocks then act through the KS response
(J − ½ c_x K + f_xc) before the Z-vector right-hand side.

**How: embed, don't widen.** The pair-coefficient gradient G(p, q)
(`build_dh_pair_coefficient_gradient`; dE_pair = Σ G(p, q) U(p, q) for
dC = C U) has rows over the whole orbital frame it is handed and nonzero
columns only where amplitudes live. So the existing pipeline, run over the
full KS frame with the amplitudes embedded (zero wherever an index is frozen),
produces the frozen rows of G, the frozen-orbital rotations in the Eq. 40
right-hand side, and a response side over the full frame, with no builder
resized. This is PySCF's construction for MP2 (`grad/mp2.py`: a full-space
Lagrangian with zero frozen amplitudes, plus `dco`, `dfv`).

- **RKS.** `embed_dh_pt2_in_full_frame` (`src/dft/dh_pt2_gradient.cpp`)
  builds a full-frame `RMP2Result`: every KS orbital and energy, and a
  `t2_source` that wraps the active one, `make_rmp2_embedded_t2_source`
  (`src/post_hf/mp2_t2_storage.cpp`). It holds no amplitudes, reads one inner
  tile per request (the frame-to-active map is increasing) and returns zero
  on frozen indices, so the amplitude-ownership audit still sees the compact
  path. `active_mo` keeps listing the active orbitals, which is how
  `build_dh_stationary_products` knows which are frozen. The driver
  (`compute_analytic_dh_gradient`) builds the frame when the PT2 result spans
  fewer orbitals than the SCF.
- **UKS.** The UMP2 amplitudes are resident arrays, so the driver
  (`udh_driver.cpp`) zero-pads them into the full frame and marks every frame
  orbital active. The frozen indices travel separately (`UDHFrozenOrbitals`)
  to the RHS builder, which adds the blocks per spin, and to the U0 energy
  contract, which requires amplitudes on frozen orbitals to be exactly zero
  and checks the canonical residual of the others. U7 checks the relaxed
  density against the D′ the RHS used rather than one rebuilt from the
  amplitudes; its old form remains as a wrapper that rebuilds D′.
- **The frozen–active blocks**, per spin for UKS,
  D_fi = D_if = −G_fi / (2 (ε_f − ε_i)), go into D′ before the Eq. 41
  response. Eq. 40 now runs before Eq. 41 because it reads only the
  amplitudes and integrals.
- `planck_dft_core` declares its dependency on `planck_mp2_t2_storage`. The DH
  gradient already read T2 tiles from it; two test targets had listed the
  library themselves to make up for the missing declaration.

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

The derivation assumed the relaxed density's unit weight in Eq. 33, that G is
the scaled PT2 energy's integral part (the same G Eq. 40 uses), and the sign;
the FD gates below confirm all three, and fail without the blocks. The
standalone check of G_fi by orbital rotation was not built: the FD and the
ablation settle the sign and factor with less new code.

**Gates.** A fourth-order energy FD (`tests/dft_gradient_fd.py`, δ = 1e-3 and
2e-3 Bohr; PySCF has no valid DH gradient reference). All five cases are
pinned in `tests/regression_cases.json`:

| Case | Frozen | max \|analytic − FD\| (Ha/Bohr) |
|---|---|---|
| `water_rks_b2plyp_frozen_core_gradient_631g` (RKS, C1, Cartesian) | O 1s | 3.0e-10 |
| `water_rks_b2plyp_frozen_core_gradient_spherical_631gd` (RKS, C1, spherical) | O 1s | 1.6e-10 |
| `water_rks_b2plyp_frozen_core_virtual_gradient_631g` (RKS, C1) | O 1s, highest virtual | 2.5e-10 |
| `ch3_radical_uks_b2plyp_frozen_core_v4_gradient_631g` (UKS, C1, V4) | C 1s | 8.2e-10 |
| `ch3_radical_uks_b2plyp_frozen_core_v4_gradient_spherical_631gd` (UKS, C1, V4) | C 1s | 8.1e-10 |

- **Each block is needed:** without the frozen–active blocks the FD misses by
  1.9e-5 (RKS, Cartesian water) and 5.8e-6 Ha/Bohr (UKS, CH3).
- **The frozen virtual is real:** its bare PT2 correction is −0.1370630913 Eh
  against −0.1575595570 with the core alone.
- **Nothing else moved:** with nothing frozen no frame is built. The 11
  all-electron DH gradient cases give byte-identical full-precision output
  before and after the RKS change, and again before and after the UKS change.
- The RKS refusal case `water_rks_b2plyp_frozen_gradient_rejected_sto3g` is
  retired. On the C2v water / STO-3G input it marked, the gradient now matches
  its FD to 2.1e-9 Ha/Bohr. The RI and level-shift refusals stay.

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
