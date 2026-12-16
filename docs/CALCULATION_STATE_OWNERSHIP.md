# Who should own a calculation's state, and how should it move to a new geometry?

Answered 2026-12-13 (opened as a scope 2026-12-12). Status lives in
`vault/Status/`.

## Answer

**One transition, `SCF::move_to_geometry`, moves a calculation to a new
geometry and is the only code that does; the two caches that outlive their
configuration carry the key they were built for; and the results a run publishes
live in one object that every move clears.**

`Calculator` stays the root object that the parser fills and the drivers pass
around. What changed is who may change its derived state, and when:

| Owner | Holds | Lifetime | Changed by |
| --- | --- | --- | --- |
| configuration | the `Options*` blocks, `_calculation`, `_correlation`, optimization settings | the run | the parser; a few driver writes remain (see [Ruled out](#ruled-out)) |
| geometry | `Molecule`: input and standard coordinates, units, frame | until the next move | the callers set `_standard`; the transition syncs the frames |
| working state | `_shells`, `_overlap`, `_hcore`, `_eri`, `_symm_skeleton_eri`, the SAO basis, group and integral symmetry operations, the RI caches | one geometry and basis | rebuilt or dropped by the transition; `_eri` and RI keyed by `CacheKey` |
| SCF state | `_info._scf` (`DataSCF`, with its `DensityProvenance`), convergence | one SCF | the SCF loops; replaced by the transition |
| results | `Calculator::Results`: energies, gradient, Hessian and spectra, multipoles, polarizability | one geometry | the methods that compute them; cleared by the transition |

`ResolvedGridSpec` and `PCMState`/`PCMResult`, which already separated policy,
prepared state and per-iteration results
([C5](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md#designs-to-preserve)), were the
pattern. `DisplacementRunner` and `GradientRunner` (C4) stay the interface
optimization and frequencies consume; the transition sits behind them.

No energy, gradient or frequency changed. The double-hybrid JSON fix changed two
JSON fields, the group-operations fix adds one log line, and clearing results
stops the JSON publishing values of a geometry the run has left
([Evidence](#evidence)).

## What the audit found, and what came of it

The audit of `a37ad27a` (2026-12-05) listed four discrepancies; re-measuring them
found a fifth and a sixth, and the work found two defects.

| Finding | As measured | Outcome |
| --- | --- | --- |
| **Double-hybrid JSON energies.** The DFT front end copied `Result::total_energy`, which for a double hybrid includes the scaled PT2, into `_total_energy` just before the JSON dump. | **Live.** Water B2PLYP/STO-3G: `scf_total_energy` = `total_energy` = −75.207720883 Eh, the DH total (scaled PT2 −0.011752872 Eh); `electronic_energy` included PT2 too. No case checked DH JSON. | Fixed (`c1bb8391`, #211): `Result::pt2_energy` records the PT2 absorbed, and the front end stores `total_energy − pt2_energy`, the KS total; the DH total is the correlated total. |
| **`set_scf_mode_auto` sizing.** `initialize()` and the DFT displaced path passed the Cartesian count, the optimizer and the post-optimization symmetry SCF the working count. | **Dead.** The function acts only while the mode is `Auto` and replaces it, so the first call, `initialize()`, decides for the run. | The later calls, and the DFT `set_max_cycles_auto` call (resolved once by `initialize()` under the same "left at 0" guard), are deleted. |
| **`_eri` reused whenever non-empty**; `_symm_skeleton_eri` not cleared by `run_scf_gradient`. | **Latent.** Safe only because the SCF mode cannot change between geometries; the skeleton is cleared by each SCF loop before use. | `_eri` carries a `CacheKey`; the transition clears it. |
| **RI caches keyed on `_molecule._standard` only.** | **Latent.** No workflow changes the auxiliary basis, `ri_lindep`, spherical mode or orbital basis on one `Calculator`. | Keyed on the full `CacheKey`. |
| **Run-once guards.** `prepare_coordinates()` returns if `_is_bohr`; `initialize()` skips its SCF setup if `_info._scf.is_init`. | **A trap:** a second call after changing the inputs does nothing, silently; the hand-written moves rebuilt `_info._scf` themselves. | The transition rebuilds the SCF state itself, so nothing needs a second `initialize()`. The `is_init` guard stays: the DFT driver calls `initialize()` twice on one path, and the guard keeps a restart density. |
| **Density reuse by assumption** (`run_scf_gradient`) or by dimensions (`prepare_current_geometry`). | **Latent.** Every caller kept basis, charge, multiplicity and frame across the move. | Reused only when `DensityProvenance` matches. |
| **Group operations after a change of point group.** The post-optimization symmetry SCF rebuilt the SAO basis in the reoriented frame but kept the setup's operations. | **Live.** CH4 stretched along one bond (C3v) optimizes to Td; the symmetry SCF stopped at iteration 1: "initial density is not symmetry-adapted (max \|O P Oᵀ − P\| = 7.4e-1)". The density check caught it; no wrong energy was published, but the run lost its symmetric SCF. When the group is kept (NH3, C3v → C3v) the frame is the same and the result was right (−55.4554197897 Eh, equal to a fresh symmetric single point). | The operations are frame-bound like the SAO basis: the transition drops both, and one function (`enable_symmetry_blocking`) builds both at setup and in the symmetry SCF. CH4 now reaches Td with 24 operations at −39.7268636626 Eh, equal to a fresh symmetric single point. |
| **The RI-JK refusal of full symmetry never fired.** It read `_use_full_symmetry` before anything set it (since `f7cb01fc`). | **Live, cost only.** RI-JK runs with symmetry kept operations nothing used (every SCF loop takes the fitted Fock first), and a direct RI-JK SCF built the exact full-symmetry skeleton ERI anyway (1.0 MB on water / 6-31G*). | RI-JK with symmetry is a supported, gated workflow (`water_rhf_rijk_analytic_hessian_631gd_symm`), so the refusal was deleted, not revived; the operations are not built under RI-JK ([RI_JK_ROUTINE.md](RI_JK_ROUTINE.md)). |

Before the transition, five sites wrote the move out by hand: `Opt::run_scf_gradient`
(optimization and the semi-numerical Hessian), the DFT `prepare_current_geometry`
(gradients, optimization, frequencies), the post-optimization symmetry SCF, the DFT
energy-FD displacements and Hessian reference restore (through
`prepare_current_geometry`), and the checkpoint restarts (which run before the
first setup and needed no change). Each repeated some of: frame sync, basis
re-read, density save, `DataSCF` reset, SCF mode, correlated-energy reset, SAO
off, nuclear repulsion, one-electron rebuild.

## The transition

`SCF::move_to_geometry(calc, DensityReuse)` (`src/scf/working_state.{h,cpp}`)
moves to the current `_molecule._standard`, in order:

1. sync the coordinate frames;
2. drop the SAO basis and the group operations (`reset_sao_state`);
3. re-read the basis;
4. swap in a fresh `DataSCF`, keeping the old one only to decide density reuse;
5. clear `_is_converged`, `_eri` and `_results`;
6. recompute nuclear repulsion and rebuild the one-electron working state;
7. with `DensityReuse::IfCompatible`, carry the density over when its
   provenance matches, otherwise log `Geometry Move :` and leave the guess to the
   caller.

It returns the shell pairs and whether the density carried over. The SCF mode
and cycle limit are not touched: `initialize()` resolves them once. Left with the
callers, which already rebuild them per geometry: PCM, the DFT grids, the DFT
symmetry switch-off and the KS guess fallback.

It takes no coordinates. The DFT energy-FD and Hessian restore set `_standard` and
reach it through `prepare_current_geometry`; the geometry has no owner of its own
yet ([Not done](#not-done)).

## Which caches need a key

A key helps only where a cache outlives the configuration it was built for:

| Field | Built by | Reused later by | Needs a key? |
| --- | --- | --- | --- |
| `_overlap`, `_hcore` | setup, the transition, checkpoint load | every SCF and property | no: rebuilt by every move |
| `_eri` | the conventional SCF | post-HF, FCIQMC | **yes** |
| `_symm_skeleton_eri` | each SCF loop, cleared first | the same SCF | no |
| SAO basis, group operations | setup, the post-optimization symmetry SCF | the SCF, gated on SAO blocking | no: frame-bound, dropped by the transition |
| `_integral_symmetry_ops` | every one-electron rebuild | the integrals | no |
| RI caches (aux basis, 2c metric and factor, 3c tensor, fitted factors) | `ri_eri.cpp` only | every RI consumer | **yes** |

`CacheKey` (`types.h`) holds the coordinates, the orbital basis name and type and
the working size; for `_eri` also the engine, `tol_eri` and the integral-symmetry
flag; for RI also the auxiliary basis (path and name) and `ri_lindep`. The
attenuated RI factors already carry their own kernel and ω.
`Calculator::eri_cache_key()` and `ri_cache_key()` build the current key; the
builders store it (`_eri_key`, `_ri_cache_key`). `ensure_eri` releases a tensor
whose key differs before building afresh, and `ri_invalidate_if_key_changed`
clears every RI cache. The key is a value compared on use: public fields would
bypass a revision counter. No field moved, because the writers were already
confined (`scf.cpp`, `post_hf/integrals.cpp`, the transition and the DFT
preparation for `_eri`; `ri_eri.cpp` for RI).

## Published results

`Calculator::Results` (`_results`) holds the SCF, dispersion, solvation,
correlation and correlated totals, the gradient, the Hessian and vibrational
results, the multipoles and the polarizability; the log and the results JSON read
it. `MP2Result` stays separate: it is method state the gradient reuses, not a
published value.

The transition clears it, so a displaced or failed run cannot publish the
previous geometry's values. Three callers carry results across a move on purpose:

- the post-optimization symmetry SCF moves to the same geometry in another frame,
  so it keeps the optimization's results and its SCF replaces the SCF energy;
- `Freq::compute_hessian` and the DFT energy-FD gradient rerun their reference
  after the displacements, which republishes its energy and gradient;
  `Results::keep_properties_from` brings back the multipoles and polarizability
  the rerun does not recompute.

What this changed: after imaginary-mode following, the JSON no longer publishes
the starting geometry's Hessian and frequencies; after an HF optimization without
a post-optimization symmetry SCF, it would no longer publish the starting
geometry's dipole or polarizability (no gated case has one).

## Density provenance

`DataSCF::provenance` (`DensityProvenance`: basis name and type, working size,
electron count, multiplicity, restricted or not) is set wherever the arrays are
built: `initialize()`, the transition, the RHF → UHF stability promotion. A
density carries over only when the stored provenance equals the new one and the
matrices are square in the working size. Size alone does not tell an equal-size
basis (3-21G against 6-31G on water), another charge or another spin state
apart. No current workflow takes the refusal branch.

## Evidence

Measured 2026-12-13 on macOS/GCC 15, sequentially on one build (#220):

- **Logs** of the 161 gradient, optimization and frequency cases (322 runs, one
  and four threads; HF, DFT, MP2, PCM, RI, spherical, symmetry on and off)
  against a baseline built from `ad05dfb9`, the commit before the transition.
  Apart from timings, the differences are only the group-operations lines: 11
  symmetric optimizations gain "Full Symmetry : N point-group operations enabled"
  in the post-optimization symmetry SCF, and
  `water_rhf_rijk_analytic_hessian_631gd_symm` loses its setup one. No energy,
  gradient or frequency line differs; only the `*_rejected` cases exit non-zero,
  as in the baseline.
- **JSON** of the same runs: 232 files, 4 differ, all imaginary-mode following
  (`linear_water_imagfollow_{analytic,numerical}_sto3g`, both thread counts).
- Build contracts (built binding); 102 CTests and 297 core cases at one and at
  four threads; MPI smoke. At four threads `planck-hessian-terms` and
  `planck-rys-box-invariance` timed out once, at 25–35× their one-thread times
  during host sleep; alone they pass in 230 and 95 s.
- Unit tests. `working_state_rebuild`: a move clears `_eri`, the SAO basis, the
  group operations, convergence and every published result; density reuse is
  refused for an equal-size basis, another charge and another multiplicity; each
  `_eri` key component (coordinates, basis name and type, engine, `tol_eri`,
  integral symmetry) drops the stored tensor and an unchanged key returns it.
  `ri_cache_invalidation`: each RI key component (auxiliary basis, `ri_lindep`,
  orbital basis and type, coordinates) rebuilds the metric and an unchanged key
  reuses it.
- The double-hybrid fix: `water_rks_b2plyp_spherical_631gd` and
  `water_cation_uks_b2plyp_spherical_631gd` check `scf_total_energy` and
  `total_energy` in the JSON against PySCF (1e-9; without the fix the RKS check
  reads −76.33329570, the DH total); on water B2PLYP/STO-3G and H2O2⁺ UKS B2PLYP,
  `total_energy − scf_total_energy` equals the logged scaled PT2 (−0.0117528721
  and −0.0449871922 Eh); 297/297 core cases.

## Ruled out

- **Immutable configuration after parsing**, for now. Drivers still write the
  options: `run_scf_gradient` saves and restores `_scf._guess`, DFT turns
  `_geometry._use_symm` off when a symmetry blocker fires, `set_scf_mode_auto`
  resolves `_mode`. Each needs an owner first.
- **A revision counter for cache validity:** public fields bypass it.
- **Deep copies of `Calculator` per displacement** as the transition mechanism:
  they copy the ERI and RI tensors.
- **A results object for its own sake:** it is justified by the stale-result and
  double-hybrid JSON cases, not by shape.
- **Reviving the RI-JK full-symmetry refusal:** it would refuse a supported,
  gated workflow; the operations are simply not built.
- **A key on every geometry-derived field:** only `_eri` and the RI caches outlive
  their configuration; the rest are rebuilt by every move or live inside one SCF.

## Peak memory (2026-12-14)

The transition adds no tensor copy. Water dimer, aug-cc-pVDZ (Cartesian), RHF
geometry optimization to 1e-3 Ha/Bohr, four threads, `/usr/bin/time -l`, against
the pre-transition binaries (`build/Release/`, `ad05dfb9`):

| Case | Peak RSS before | after | Final energy, both | Steps |
| --- | --- | --- | --- | --- |
| Conventional ERI (437.6 MB tensor, rebuilt at each of 12 geometries) | 489.0 MB | 487.7 MB | −152.0908426565 Eh | 9 |
| RI-JK, def2-universal-JKFIT | 101.30 MB | 101.29 MB | −152.0907914224 Eh | 9 |

A second ERI tensor alive across a move would have taken the conventional peak to
about 925 MB.

## Not done

- **Grouping the working state into a `WorkingState` behind accessors**, which
  would also give the geometry an owner and let the transition take the
  coordinates. About 300 references in some 40 source and 19 test files, for
  compile-time enforcement of an ownership the keys already make safe at the two
  reuse points. With A3, when the drivers that write these fields are split, or
  sooner if a third reused cache appears.
- **The frame in `DensityProvenance`.** No caller reuses a density across a
  reorientation (the post-optimization symmetry SCF starts fresh), and telling a
  rotation from a displacement needs a frame identity that does not exist yet.
- **A failed SCF after a move** is covered only by the clear-on-move test.

## Not in this scope

Extracting the SCF and response services out of the drivers is A3 of
[the audit](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md); the transition is the seam it
will call and moves no algorithm. PCM and the DFT grids stay with their callers.
