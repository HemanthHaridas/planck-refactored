# Scope: what does the double-hybrid gradient need to run on fitted integrals (RI-DH, O9)?

Scoped 2026-12-29. Open Work §2 step 1 (item 8); step 3 of
`docs/DH_GRADIENT_EXTENSIONS_SCOPE.md`. Builds on `docs/DH_IMPLEMENTATION.md`
(follow its §9 extension rules), `docs/UDH_GRADIENT_ONE_ARCHITECTURE.md`,
`docs/RI_MP2_GRADIENT_RESPONSE.md` and `docs/RI_JK_ROUTINE.md`. The scope
expires when it lands; rewrite it then as the answer.

## Short answer

- **What exists.** A DH single point already takes `mp2_use_ri`: the compact
  RMP2 amplitude source has an RI branch (`for_each_rmp2_direct_ovov_pair_tile`)
  and UMP2 builds its (ia|jb) from fitted factors. The RI module has
  everything the gradient needs on the integral side: fitted MO blocks
  (`build_ri_mo_block`), the three-index pair density
  (`build_ri_gamma3_from_pair_blocks`), and its contraction with the 3c and
  2c derivatives, metric term included (`build_ri_two_electron_gradient`).
  The RI-MP2 gradient uses all three.
- **What blocks it.** Two DH functions are hard-wired to four-centre
  integrals, and both serve RKS and UKS:
  - `build_dh_eq40_mo_eri_blocks_direct` (`src/dft/dh_integrals.cpp`) makes
    the five Eq. 40 sectors from the conventional AO tensor
    (`ensure_eri`). That tensor is the one N⁴ object left in a DH gradient.
  - `contract_dh_eq33_two_electron_direct` contracts the Eq. 46 separable
    and Eq. 47 pair densities with exact derivative integrals.
  `validate_dh_gradient_pt2_options` refuses `mp2_use_ri` because of them:
  RI PT2 with the conventional Lagrangian missed its own energy FD by
  4.8e-7 Ha/Bohr.
- **What is new.** RI does not change the theory. The Lagrangian is the
  same; every PT2 integral in it becomes the fitted one. So the work is one
  integral source for the Eq. 40 sectors, and a fitted Eq. 47 contraction.
  The KS reference and its response stay exact (the RI-MP2 lesson: a fitted
  CPHF misses by ~4e-6), and so does the separable Eq. 46 term, which comes
  from the KS reference.
- **RI-JK is a separate step.** `scf_ri_jk` changes the KS energy itself, so
  the response operator, Eq. 46 and the reference gradient all become
  fitted. The DH row of `FUNCTIONAL_SUPPORT` refuses RI-JK in every
  workflow today, single points included.
- **The conventional path is slow for reasons RI does not touch.** See the
  baseline below. Two of them sit in shared code; step 1 fixed them
  (2026-12-29: 146 → 91 s on H2O2 cc-pVDZ, gradients equal).

## Baseline (conventional, 2026-12-29)

C1 H2O2, B2PLYP, Cartesian, `grid fine`, 4 threads, Apple M-series, the
2026-12-28 build of the ROHF stack (DH code as on `devel`):

| Basis | AOs | Wall | Peak RSS |
|---|---:|---:|---:|
| 6-31G* | 34 | 75 s | 837 MB |
| cc-pVDZ | 40 | 146 s | 967 MB |

Sampling the cc-pVDZ run (`sample`, four 5 s windows after the SCF):

- Every window is inside `contract_dh_eq33_two_electron_direct`, on the main
  thread only. The Eq. 33 two-electron contraction is unthreaded.
- It walks single AO-function quartets and calls
  `ObaraSaika::_compute_eri_deriv_elem` for each, with no shell grouping and
  no screening: N⁴ derivative-element calls.
- About half the samples are in `ScratchT2Source::read`
  (`src/post_hf/mp2_t2_storage.cpp`). It reopens the amplitude scratch file
  on every call and then seeks and reads one `double` at a time.
- The peak RSS is not the ERI tensor (40⁴ × 8 B = 20 MB). It is the dense
  AO grid and its Hessian, which the DH paths still take from
  `PreparedSystem::dense_ao()`. Fixed 2026-12-29
  (`docs/DFT_DENSE_AO_RETIREMENT.md`): the same gradient peaks at 402 MB.

The four-centre tensor grows as nb⁴: 1.4 GB at 116 AOs (water dimer
cc-pVTZ), 65 GB at 300.

## Steps, in order

### 1. The amplitude scratch source and the Eq. 46 loop (shared, no RI): done

Done 2026-12-29.

- `ScratchT2Source` keeps one open stream and reads a tile as one contiguous
  run per tile row (its q ≥ p part) and one per tile column (its q < p part,
  transposed). `planck-dh-pt2-amplitude-density` now reads seven tiles of a
  synthetic 12-pair source, above, below and across the packed diagonal,
  exactly. Dropping the transposed runs fails it.
- The separable Eq. 46 term goes through the shared, threaded, screened
  `two_electron_gradient` loop (4Γ, since the loop returns ¼ of the ordered
  sum), as the RMP2 gradient's separable term does. The per-quartet
  traversal carries only the Eq. 47 pair part, and is skipped when there is
  none.
- Gradients equal the old ones to the printed digit: identical on H2O2
  cc-pVDZ, 4e-12 on 6-31G* (Schwarz screening at `tol_eri`). All 25 DH
  regression cases and the 17 DH unit tests pass.

After this step (same inputs as the baseline):

| Basis | Wall | sys | Peak RSS |
|---|---:|---:|---:|
| 6-31G* | 75 → 43 s | 37 → 3 s | 837 → 676 MB |
| cc-pVDZ | 146 → 91–94 s | 58 → 4 s | 967 → 982–1103 MB |

The peak moves by ±130 MB between identical runs, so it is unchanged within
noise; this step was not a memory step. What is left of the gradient phase is
the Eq. 47 per-element derivative traversal, mostly on one thread (cc-pVDZ:
135 s user over 94 s wall). Step 4 replaces it under RI. The conventional
traversal keeps it: threading or shell-grouping it is a separate change.

### 2. The RI-DH energy, gated: done

Done 2026-12-29. `water_rks_b2plyp_ri_energy_spherical_631gd` and
`ch3_radical_uks_b2plyp_ri_energy_spherical_631gd` (spherical 6-31G*,
cc-pVDZ-RIFIT, default grid, `core`) are pinned to PySCF 2.15:
`dft.RKS`/`UKS`, then `mp.dfmp2.DFMP2` / `mp.dfump2.DFUMP2` on the KS
orbitals with `with_df` set to Planck's auxiliary basis (else PySCF picks its
own mp2fit set), `e_corr × 0.27`. `tests/pyscf/default_grid_references.py`
now does this whenever a case sets `mp2_use_ri`.

| Case | PySCF | Planck | Δ | conventional twin's Δ |
|---|---:|---:|---:|---:|
| RKS water | −76.33334113134535 | −76.33334113136179 | 1.6e-11 | 1.6e-11 |
| UKS CH3 | −39.7642184380498 | −39.76421843803548 | 1.4e-11 | 1.4e-11 |

RI adds nothing to the offset the KS part already has. RI moves the water
PT2 term by 3.1e-5 Eh against conventional PT2.

### 3. One integral source for the Eq. 40 sectors: done

Done 2026-12-29. `build_dh_eq40_mo_eri_blocks` (`src/dft/dh_integrals.cpp`)
takes a `DHEq40IntegralSource`: the conventional AO tensor, or the fitted
pair factors. `dh_eq40_integral_source` picks the one the PT2 energy used
(fitted under `mp2_use_ri`, with the RI cache primed and no AO tensor built),
and both callers (RKS in `ks_evaluator.cpp`, UKS per spin pair in
`udh_driver.cpp`) take it from there. Under RI the six fitted MO blocks
(oo, ov, vv per electron) are built once; each sector is one `fitted_gram`
product, whose column-major result is the row-major (pq),(rs) layout
`transform_eri` gives, summed over MPI ranks. B_vv is v²·naux.

- `planck-dh-eq40-ri-sectors`: on water / STO-3G with cc-pVDZ-RIFIT, all
  five sectors equal the conventional builder run on the fitted AO tensor,
  rebuilt test-side from the unpacked factors, to ≤ 8e-16 relative. Cases:
  one frame twice (RKS), a spin pair with unequal counts (UKS ab), and an
  empty occupied space (empty sectors). Swapping the product's operands
  (a transposed layout) fails every non-symmetric sector.
- The DH gradient still refuses `mp2_use_ri` until step 5, so production
  results are unchanged; the conventional source runs the same
  `transform_eri` as before.

### 4. Eq. 47 on fitted derivatives: done

Done 2026-12-29. Under `mp2_use_ri` the Eq. 33 two-electron callback
(`contract_dh_eq33_two_electron_direct`, `src/dft/dh_integrals.cpp`) sends the
pair channels to `contract_dh_eq47_fitted` in place of the per-quartet
four-centre traversal: each channel becomes an `RI::PairDensityBlock`, the
three-index density comes from `build_ri_gamma3_from_pair_blocks`, and
`build_ri_two_electron_gradient` contracts it with the streamed 3c/2c
derivatives (metric term included). The weight is 1: the RI gradient returns
½ Σ G d for the bra-symmetrized G = P + P(μ↔ν), which is Σ P d.

- **One pair-block mechanism.** `PairDensityBlock` takes, in place of a
  resident `t`, a `fill(i_begin, i_count, out)` that writes rows of t by
  occupied tile, the layout the DH channels already fill. The shared core
  (`for_each_pair_block_w`) forms t·ket one tile at a time (≤ 64 MB), so no
  amplitude copy exists. RI-MP2 keeps its resident blocks.
- **Bra ↔ ket symmetry (found here).** `build_ri_two_electron_gradient`
  differentiates the bra leg with dJ and doubles it, which is right only for a
  density symmetric under bra ↔ ket. The RI-MP2 blocks are; a UKS αβ DH
  channel (α bra, β ket) is not, and the four-centre path never needed it. A
  block now says `symmetrize`, and the core adds half of its bra ↔ ket image
  (H = tᵀ·bra, streamed from the same tiles). The DH channels set it.
- **Working-basis MOs.** `DHPairChannel` carries `c_s_working`/`c_t_working`
  beside its Cartesian MOs; the RKS driver passes `working_mo_coeff`, the UKS
  driver its working spin coefficients.
- `planck-dh-ri-integrals` (the step-3 test, renamed): through the production
  callback, two synthetic channels (one frame twice; a spin pair with unequal
  counts and scale 2; amplitudes without pair symmetry) equal the dense
  contraction of the fitted four-centre derivative dJ V⁻¹ Jᵀ + J V⁻¹ dJᵀ −
  J V⁻¹ dV V⁻¹ Jᵀ to 2.6e-15 relative. Without `symmetrize` it misses by
  0.70; an oracle that forms V⁻¹ explicitly instead of solving loses five
  digits (3e-10), so it solves.
- Still refused in production until step 5.

### 5. RKS RI-DH gradient, then UKS: done

Done 2026-12-29. The `mp2_use_ri` refusal is lifted in
`validate_dh_gradient_pt2_options`, and in the two UKS checks behind it (the
UDH driver's scope and the U0 energy contract, whose direct `ovov` integrals
are now the fitted ones). Geomopt and frequencies follow through the existing
driver. The KS reference and its response stay exact; every PT2 integral in
the Lagrangian is fitted (steps 3–4).

Central energy FD of `tests/dh_cartesian_fd_audit.py`, every Cartesian
coordinate, steps 1e-4 and 2e-4 Å, cc-pVDZ-RIFIT, gate 5e-8 Ha/Bohr:

| Fixture | max \|analytic − FD\| (1e-4 / 2e-4) |
|---|---:|
| RKS water / STO-3G (the old refusal case) | 2.0e-9 / 6.1e-9 |
| RKS C1 H2O2 / spherical 6-31G* | 3.2e-9 / 7.8e-9 |
| RKS C1 water / 6-31G, O 1s frozen | 3.8e-9 / 1.5e-8 |
| UKS C1 CH3 / spherical 6-31G*, V4 grid | 3.6e-9 / 1.1e-8 |
| UKS H2O2 cation / STO-3G, V4 grid | 1.0e-7 / 4.0e-7 (central); 4.2e-9 Richardson |

The cation's central differences fail the gate, but by the FD's own
truncation, not the gradient's: its error quadruples when the step doubles
(the two O y components), and the Richardson value (4 FD(h) − FD(2h))/3
equals the analytic gradient to 4.2e-9 on every component. Its conventional
twin was pinned against a fourth-order FD for the same reason.

- `water_rks_b2plyp_ri_gradient_rejected_sto3g` is now
  `water_rks_b2plyp_ri_gradient_sto3g` (smoke, core), and three RI twins are
  pinned beside their conventional cases:
  `h2o2_rks_b2plyp_ri_gradient_spherical_631gd`,
  `water_rks_b2plyp_ri_frozen_core_gradient_631g`,
  `ch3_radical_uks_b2plyp_ri_v4_gradient_spherical_631gd`, all to Planck's
  analytic gradient (PySCF has no DF-DH gradient).
- Speed: the spherical H2O2 gradient takes 2.3 s with RI PT2 against 34 s
  conventional, which spends nearly all of it in the per-quartet Eq. 47
  traversal (step 1's baseline).

### 6. RI-JK reference

Admit `scf_ri_jk` with global DH (the DH row's `ri_jk` column). The KS SCF,
its gradient and the fitted KS orbital Hessian (SOSCF, stability) exist for
global hybrids. New: the DH response operator from the fitted J/K, and the
separable Eq. 46 term from the fitted derivatives with the bilinear D ⊗ P
(the same three-index form `build_scf_gamma3` uses for P ⊗ P). Gate: FD of
the RI-JK + RI-PT2 energy. With this step a DH gradient has no four-centre
integral anywhere.

## Not in this scope

- Range-separated DH gradients, solvent, SCS/DOS, meta-GGA DH, DH TDDFT
  (Open Work §2, nice to have).
- RI-DH under MPI: the RI pieces split over ranks (`docs/RI_MPI_SCOPE.md`),
  but the DH Z-vector and XC terms are not gated under MPI.
- The DH grid memory, which set the peak: done separately,
  `docs/DFT_DENSE_AO_RETIREMENT.md`.
