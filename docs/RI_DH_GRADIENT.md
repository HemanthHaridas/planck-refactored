# How does the double-hybrid gradient run on fitted integrals (RI-DH, O9)?

Answered 2026-12-29 (built in six steps on `dh/ri-dh`). Open Work §2 item 8;
step 3 of `docs/DH_GRADIENT_EXTENSIONS_SCOPE.md`. Builds on
`docs/DH_IMPLEMENTATION.md` (its §9 extension rules),
`docs/UDH_GRADIENT_ONE_ARCHITECTURE.md`, `docs/RI_MP2_GRADIENT_RESPONSE.md` and
`docs/RI_JK_ROUTINE.md`.

## Short answer

- **RI does not change the theory.** The DH Lagrangian is the same; each
  integral in it is the one the energy used. Two options, independent:
  - `mp2_use_ri` fits every PT2 integral: the Eq. 40 MO sectors and the
    Eq. 47 pair term. The KS reference and its response stay exact.
  - `scf_ri_jk` fits the KS reference: the SCF, its gradient, the Z-vector
    response operator and the separable Eq. 46 term.
  With both, a DH gradient evaluates no four-centre integral at all.
- **RKS and UKS, Cartesian, spherical and frozen core**, geomopt and
  frequencies through the existing driver. Global double hybrids;
  range-separated DH gradients stay refused.
- **Equal to the energy FD to ≤ 4.5e-9 Ha/Bohr** on every fixture (tables
  below), energies equal to PySCF density fitting to 1.6e-11 Eh. PySCF has no
  DF-DH gradient, so FD is the gradient reference.
- **Speed:** C1 H2O2 B2PLYP / spherical 6-31G* gradient 34 s conventional,
  2.3 s with RI PT2. The conventional time is nearly all the per-quartet
  Eq. 47 traversal, which RI replaces.

## The pieces

| Piece | Conventional | Fitted | Where |
|---|---|---|---|
| Eq. 40 sectors | `transform_eri` of the AO tensor | one `fitted_gram` of two fitted MO blocks per sector | `build_dh_eq40_mo_eri_blocks`, `dh_eq40_integral_source` |
| Eq. 47 pair term | per-quartet derivative traversal | `build_ri_gamma3_from_pair_blocks` + `build_ri_two_electron_gradient` | `contract_dh_eq47_fitted` |
| Eq. 46 separable | shared screened gradient loop | bilinear form of `build_ri_scf_two_electron_gradient` | `DHFittedJK::separable_gradient` |
| Z-vector response J/K | direct J/K builds | `build_ri_j`, `build_ri_k` | `DHFittedJK`, `make_dh_fitted_response` |

All in `src/dft/dh_integrals.cpp`; the RI core in `src/post_hf/ri/ri_eri.cpp`.

### Decisions that are not obvious

- **One pair-block mechanism.** `RI::PairDensityBlock` takes either a
  resident `t` (RI-MP2) or a `fill(i_begin, i_count, out)` that writes rows
  of t by occupied tile, the layout the DH amplitude channels already fill.
  The shared core forms t·ket one tile at a time (≤ 64 MB), so the DH
  amplitudes are never copied.
- **Bra ↔ ket symmetry.** `build_ri_two_electron_gradient` differentiates
  the bra leg and doubles it, which is right only for a density symmetric
  under bra ↔ ket. RI-MP2's blocks are; the UKS αβ DH channel (α bra, β ket)
  is not, and the four-centre path never needed the symmetry. A block marked
  `symmetrize` also contributes half its bra ↔ ket image (H = tᵀ·bra,
  streamed from the same tiles). Without it the Eq. 47 check misses by 0.70.
- **Working basis.** The RI fits, and the three-index density, live in the
  working basis; the DH code works on Cartesian AO matrices lifted from it,
  M_cart = Cᵀ M_w C. Pair channels carry working-basis MOs beside their
  Cartesian ones. For J/K and Eq. 46, `DHFittedJK` recovers the working
  matrix exactly, D_w = G⁻¹ C D_cart Cᵀ G⁻¹ with G = C Cᵀ, and maps a working
  result back as Cᵀ G⁻¹ M_w G⁻¹ C, so every contraction with a lifted matrix
  sees the fitted working-basis operator (identity maps in a Cartesian basis).
- **Eq. 46 by polarization.** f(X) = `build_ri_scf_two_electron_gradient`(X,
  0, terms) is ¼ Σ Γ(X) d, quadratic in X. Its bilinear part gives each
  piece: Σ D(μν)P(κτ) d = C(D+P) − C(D) − C(P) with C = f(·, {}), and
  Σ D(μκ)P(ντ) d = −[E(D+P) − E(D) − E(P)] with E = f(·, {K}) − C. This costs
  3 + 6 RI gradient passes per exchange term (`ponytail:` in the code; a
  bilinear three-index density would take one).
- **The KS response stays exact under RI PT2 alone.** The RI-MP2 lesson: a
  response operator that is not the SCF's misses the energy FD by ~4e-6.
  Under RI-JK the response is fitted because the SCF is.

## Shared fixes made on the way

- `ScratchT2Source` reopened its amplitude file on every read and read one
  `double` per seek; it keeps one stream and reads contiguous tile runs.
- The conventional separable Eq. 46 term moved from the unthreaded
  per-quartet traversal to the shared threaded, screened gradient loop.
- Together, H2O2 B2PLYP / cc-pVDZ conventional gradient 146 → 91 s,
  gradients equal to the printed digit (4e-12 from screening).
- The grid memory that set the DH peak (967 → 402 MB):
  `docs/DFT_DENSE_AO_RETIREMENT.md`.

## Validation

**Component gates** (`planck-dh-ri-integrals`, water / STO-3G,
cc-pVDZ-RIFIT), each against the dense fitted four-centre tensor or its
derivative dJ V⁻¹ Jᵀ + J V⁻¹ dJᵀ − J V⁻¹ dV V⁻¹ Jᵀ rebuilt in the test (the
oracle solves with V instead of inverting it; an explicit V⁻¹ loses five
digits):

| Piece | Agreement | Mutation caught |
|---|---:|---|
| Eq. 40 sectors (RKS frame, UKS spin pair, empty space) | ≤ 8e-16 | transposed layout |
| Eq. 47 pair term (synthetic channels without pair symmetry) | 2.6e-15 | `symmetrize` off |
| Eq. 46 separable under RI-JK (Coulomb pair, two exchange terms) | 5.8e-15 | exchange sign |

**Energies** against PySCF 2.15 (`tests/pyscf/default_grid_references.py`:
`density_fit` and `DFMP2`/`DFUMP2` with Planck's auxiliary basis):

| Case | Δ to PySCF |
|---|---:|
| `water_rks_b2plyp_ri_energy_spherical_631gd` (RI PT2) | 1.6e-11 |
| `ch3_radical_uks_b2plyp_ri_energy_spherical_631gd` (RI PT2) | 1.4e-11 |
| `water_rks_b2plyp_rijk_ri_energy_spherical_631gd` (RI-JK + RI PT2) | 1.6e-11 |

These are the conventional twins' own offsets (the KS grid floor).

**Gradients:** central energy FD of `tests/dh_cartesian_fd_audit.py`, every
Cartesian coordinate, steps 1e-4 and 2e-4 Å, cc-pVDZ-RIFIT, gate 5e-8
Ha/Bohr; max |analytic − FD| at the two steps:

| Fixture | RI PT2 | RI-JK + RI PT2 |
|---|---:|---:|
| RKS water / STO-3G | 2.0e-9 / 6.1e-9 | 1.4e-9 / 6.0e-9 |
| RKS C1 H2O2 / spherical 6-31G* | 3.2e-9 / 7.8e-9 | 4.5e-9 / 8.3e-9 |
| RKS C1 water / 6-31G, O 1s frozen | 3.8e-9 / 1.5e-8 | 3.9e-9 / 1.5e-8 |
| UKS C1 CH3 / spherical 6-31G*, V4 grid | 3.6e-9 / 1.1e-8 | 3.5e-9 / 1.0e-8 |
| UKS H2O2 cation / STO-3G, V4 grid | 4.2e-9 (Richardson) | — |

The cation's central differences (1.0e-7 / 4.0e-7) fail the gate by the
FD's own truncation: the error quadruples with the step (the two O y
components), and (4 FD(h) − FD(2h))/3 equals the analytic gradient to
4.2e-9. Its conventional twin was pinned against a fourth-order FD for the
same reason.

**Regression cases** (pinned to Planck's analytic gradient after the FD
passed): `water_rks_b2plyp_ri_gradient_sto3g` (smoke; formerly the refusal
case, which before 2026-11-20 ran with the conventional Lagrangian and missed
its FD by 4.8e-7), `h2o2_rks_b2plyp_ri_gradient_spherical_631gd`,
`water_rks_b2plyp_ri_frozen_core_gradient_631g`,
`ch3_radical_uks_b2plyp_ri_v4_gradient_spherical_631gd`,
`h2o2_rks_b2plyp_rijk_ri_gradient_spherical_631gd`,
`ch3_radical_uks_b2plyp_rijk_ri_v4_gradient_spherical_631gd`, and the three
energies above.

## Not done

- Range-separated DH gradients, solvent, SCS/DOS, meta-GGA DH, DH TDDFT
  (Open Work §2, nice to have). Under RI-JK they would also need the
  attenuated fits in `DHFittedJK`, which takes one Coulomb-kernel exchange.
- RI-DH scaling under MPI is not measured. The RI pieces and the grid terms
  split over ranks and are gated (`docs/DH_GRADIENT_PARALLEL_SCOPE.md`).
- The conventional Eq. 47 traversal is still per AO quartet and mostly on
  one thread; RI replaces it, but threading or shell-grouping it would speed
  up conventional DH gradients.
