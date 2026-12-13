# Who should own a calculation's state, and how should it move to a new geometry?

A2 in [the infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md). Done and
open work are tracked in [Open Work](../vault/Status/Open%20Work.md).

## Status (2026-12-13)

Stages 0–4 implemented, none merged: stage 0 in [#211](https://github.com/HemanthHaridas/planck-refactored/pull/211),
this scope in #212, stages 1, 2a, 2b, 3 and 4 locally qualified in
[#220](https://github.com/HemanthHaridas/planck-refactored/pull/220) (`a2/geometry-transition`,
stacked on #212 on #211). 2c is deferred to A3. What is left is in
[INFRASTRUCTURE_HANDOFF.md](INFRASTRUCTURE_HANDOFF.md).

| Stage | What it does | State |
| --- | --- | --- |
| 0 | Fix the double-hybrid JSON energies | locally qualified, `c1bb8391`, [#211](https://github.com/HemanthHaridas/planck-refactored/pull/211) |
| 1 | One geometry transition, replacing five hand-written sequences | locally qualified, #220 |
| 2a | Value keys on the two reused caches (`_eri`, RI) | qualified |
| 2b | The Final Symmetry SCF's group operations | **defect found and fixed**: stale operations after a change of point group; qualified |
| 2c | Grouping the working state behind accessors | deferred to A3 |
| 3 | Published results, cleared by the transition | qualified |
| 4 | Density reuse checked by provenance, not dimensions | qualified, inside 1, without the frame |
| — | Immutable configuration after parsing | not proposed (see [Ruled out](#ruled-out)) |

Order taken (2026-12-12): 1 with 4 inside it, then 2, then 3.

## Answer in brief

`Calculator` stays the root object that the parser fills and the drivers pass
around. What changes is who may change its derived state, and when:

1. **One transition function moves a calculation to a new geometry or basis.**
   It re-reads the basis, rebuilds the working state, recomputes nuclear
   repulsion, resets the SCF state and results, and drops every cache that the
   move invalidates. Optimization, frequencies, the post-optimization symmetry
   SCF and the DFT displaced-geometry paths call it instead of repeating the
   sequence.
2. **A cache that outlives its configuration carries the key it was built
   for.** Only two do, `_eri` and the RI caches; each stores a `CacheKey`
   (coordinates, orbital basis and type, working size, plus engine, `tol_eri`
   and integral symmetry, or auxiliary basis and `ri_lindep`) and is rebuilt
   when the current key differs. Frame-bound symmetry state (SAO basis, group
   operations) is dropped by the transition and rebuilt in the new frame.
   Grouping all of it into a `WorkingState` behind accessors waits for A3.
3. **Results are published, not accumulated.** Energies, gradients and properties
   that a run reports live in `Calculator::Results`, which the transition clears
   and the drivers fill. JSON and the log read the same values.

No energy, gradient or frequency changed. Stage 0 corrected two JSON fields for
double hybrids; stage 2b adds one log line where a defect was fixed; stage 3
stops the JSON publishing values of a geometry the run has left (see
[Evidence](#evidence-2026-12-13)).

## What was measured

Four discrepancies in the audit of `a37ad27a` (2026-12-05), re-checked on today's
code, plus one found while checking them.

| Finding | Today | Consequence |
| --- | --- | --- |
| **DH JSON energies.** The DFT front end copies `Result::total_energy` into `_total_energy` just before `dump_results_json` (`dft/driver.cpp:6084`). For a double hybrid that total already includes the scaled PT2 (`:3390`). | **Live.** Water B2PLYP/STO-3G single point: `scf_total_energy` = `total_energy` = −75.207720883 Eh, the DH total; the scaled PT2 is −0.011752872 Eh. `electronic_energy` includes PT2 too. | Any JSON consumer reading the SCF energy of a DH run got the DH total. No regression case checked DH JSON. Fixed by stage 0. |
| **`set_scf_mode_auto` sizing.** `Calculator::initialize()` and the DFT displaced-geometry path pass the Cartesian count; `geomopt.cpp:56` and the HF post-optimization symmetry SCF (`hf_driver.cpp:1723`) pass `working_nbasis()`. | **Dead, not live.** The function only acts while the mode is `Auto` and replaces it, so the first call, always `initialize()`, decides for the whole run. Every later call is a no-op. | No Direct/Conventional flip. The later calls mislead readers; the transition deletes them, and the mode is resolved once. |
| **`_eri` and `_symm_skeleton_eri` not cleared by `run_scf_gradient`.** | **Latent.** The conventional build clears and rebuilds `_eri` (`scf.cpp:254`), and every SCF loop clears the skeleton before deciding to persist it (`:664`, `:1267`, `:2086`). Post-HF code reuses `_eri` whenever it is non-empty (`post_hf/integrals.cpp:30`). | Safe only because the SCF mode cannot change between geometries (row above). A direct SCF after a conventional one at another geometry would hand post-HF a stale tensor. |
| **RI cache key.** `ri_invalidate_if_geometry_moved` compares only `_molecule._standard` (`ri_eri.cpp:1028`). | **Latent.** No workflow changes the auxiliary basis, `ri_lindep`, spherical mode or orbital basis on one `Calculator` today. | A future workflow that does (a basis-set ladder, a counterpoise fragment sharing the object) reuses the wrong fit silently. |
| **Run-once guards.** `prepare_coordinates()` returns if `_is_bohr`; `initialize()` skips its SCF setup if `_info._scf.is_init`. | **Live as a trap.** A second call after mutating the inputs does nothing, without an error. | Callers work around them: the transitions rebuild `_info._scf` by hand instead of calling `initialize()`. |
| **Density reuse.** `run_scf_gradient` carries the previous density over by assumption (`geomopt.cpp:43`), `prepare_current_geometry` if its dimensions match (`dft/driver.cpp:3575`). | **Latent.** Every caller today keeps basis, charge, multiplicity and frame fixed across the move. | A reuse across a basis with the same size, a different spin state or a rotated frame would start from a wrong guess, or converge to a different state. |

### Where the transition is written out by hand

| Site | What it repeats |
| --- | --- |
| `Opt::run_scf_gradient` (`opt/geomopt.cpp:30`), used by optimization and the semi-numerical Hessian | frame sync, basis re-read, density save, `DataSCF` reset, mode, correlated-energy reset, SAO off, nuclear repulsion, `rebuild_basis_dependent_state`, PCM |
| `prepare_current_geometry` (`dft/driver.cpp:3520`), used by DFT gradients, optimization, frequencies | the same, plus symmetry off, `reset_sao_state`, `_eri.clear()`, max cycles, grids |
| Final Symmetry SCF (`hf_driver.cpp:~1700`) | basis re-read in the symmetry frame, `DataSCF` reset, mode, SAO off, nuclear repulsion |
| DFT energy-FD displacements (`dft/driver.cpp:4223`) and the Hessian reference restore (`:4509`, `:4525`) | set coordinates, then `prepare_current_geometry` |
| Checkpoint geometry restart (`hf_driver.cpp:320`, `dft/driver.cpp:634`) | set coordinates before the first setup |

`Calculator` is named in 116 source files and 40 test files; `_overlap` is read in
20 files and `_info` in 39. A field-by-field migration is wide but mechanical.

## The design

### Owners

| Owner | Holds | Lifetime | Mutated by |
| --- | --- | --- | --- |
| configuration | the `Options*` blocks, `_calculation`, `_correlation`, geometry-optimization settings | the run | the parser; drivers read it (with the exceptions under [Ruled out](#ruled-out)) |
| geometry | `Molecule`: input and standard coordinates with their units and frame | until the next transition | the transition only |
| working state | `_shells`, `_overlap`, `_hcore`, `_eri`, `_symm_skeleton_eri`, SAO data, group and integral symmetry operations, the RI caches | one geometry and basis, keyed | `WorkingState` build and invalidate functions |
| SCF state | `_info._scf` (`DataSCF`), convergence flags, DIIS | one SCF | the SCF loops; reset by the transition |
| results | energies, `_gradient`, Hessian and spectra, multipoles, polarizability, MP2/CC/CASSCF outputs | one geometry | the methods that compute them; cleared by the transition |

`ResolvedGridSpec` and `PCMState`/`PCMResult` already separate policy, prepared
state and per-iteration results ([C5](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md#designs-to-preserve)),
and are the pattern. `DisplacementRunner` and `GradientRunner` (C4) stay the
interface optimization and frequencies consume; the transition sits behind them.

### The transition

```cpp
// One geometry move. coords_bohr in the standard frame.
std::expected<GeometryState, std::string>
move_to_geometry(Calculator &calc, const Eigen::MatrixXd &coords_bohr, DensityReuse reuse);
```

In order: set the standard coordinates and sync the frames; re-read the basis;
invalidate working state whose key changed; rebuild the one-electron state and
shell pairs; recompute nuclear repulsion; reset `DataSCF` and clear the results;
carry the previous density over only if its provenance matches (stage 4). PCM and
grids stay with their callers, which already rebuild them per geometry, unless a
stage shows they belong here.

`initialize()` becomes the first transition plus the once-per-run decisions (SCF
mode, max cycles). Its `is_init` guard and `prepare_coordinates()`'s `_is_bohr`
guard go, because nothing else calls them a second time.

### Cache identity

`WorkingState` stores the key it was built for:

| Cache | Key |
| --- | --- |
| one-electron matrices, shell pairs | coordinates, orbital basis name, spherical mode, ECPs |
| `_eri` | the above, engine, `tol_eri`, integral symmetry |
| full-symmetry skeleton | the above, group operations |
| SAO, group operations | coordinates, orbital basis, point group |
| RI | coordinates, orbital basis, spherical mode, auxiliary basis name, `ri_lindep`, attenuation (`ω`, kernel) per factor set |

The key is a value compared on use, not a revision counter: public fields would
bypass a counter. Large tensors are not copied to change ownership; they move or
are cleared.

## Stages

Each stage is one reviewable change with an ordinary revert.

**0. DH JSON energies** (done, `c1bb8391`, #211). `Result` records the scaled PT2 it
absorbed (`pt2_energy`), and the front end copies `total_energy − pt2_energy`
into `_total_energy`, so it stays the KS total; the DH total is the correlated
total that the correction already set, as on the HF post-HF paths. Evidence:

- `water_rks_b2plyp_spherical_631gd` and `water_cation_uks_b2plyp_spherical_631gd`
  check `scf_total_energy` and `total_energy` in the JSON against their PySCF
  references (E_scf and E, 1e-9). Without the fix the RKS check fails with
  `scf_total_energy` = −76.33329570, the DH total.
- Water B2PLYP/STO-3G single point and gradient, and the H2O2⁺ UKS B2PLYP
  gradient: `total_energy − scf_total_energy` equals the logged scaled PT2
  (−0.0117528721 and −0.0449871922 Eh). The gradient JSON before the fix was not
  recorded.
- Core regressions on the fixed build (applied to `a1/fock-build`, four threads):
  297/297.

Non-DH runs have `pt2_energy` = 0 and are unchanged.

**1. The transition.** Introduce `move_to_geometry` and route the five sites
through it, deleting each hand-written sequence. Delete the dead
`set_scf_mode_auto` calls. Pure move: every log identical.

As implemented (`src/scf/working_state.{h,cpp}`):

- `SCF::move_to_geometry(calc, DensityReuse)` moves to the current
  `_molecule._standard` and takes no coordinates. The DFT energy-FD and Hessian
  restore sites set `_standard` and reach it through `prepare_current_geometry`.
  Taking the coordinates waits for the geometry to get its owner (2c, with A3).
- In order: sync the frames, drop the SAO basis and the group operations
  (`SCF::reset_sao_state`, moved from the DFT driver; the operations since 2b),
  re-read the basis, swap in a fresh `DataSCF`, clear `_is_converged`, `_eri`
  and the published results (since stage 3), recompute nuclear repulsion,
  rebuild the one-electron state. It returns the shell pairs and whether the density carried
  over.
- Routed: `Opt::run_scf_gradient` (optimization and the semi-numerical
  Hessian), DFT `prepare_current_geometry`, and the HF Final Symmetry SCF. The
  three `set_scf_mode_auto` calls and the DFT `set_max_cycles_auto` call, all
  no-ops after `initialize()`, are gone.
- What it changes at the sites: the HF paths now clear `_eri` and the SAO
  arrays (they only turned blocking off), and the Final Symmetry SCF now syncs
  `_coordinates` to the reoriented frame. None of these is read before it is
  rebuilt.
- Left with the callers: the DFT symmetry switch-off and KS guess fallback, PCM
  and grids. (`run_scf_gradient`'s correlated-energy reset went with stage 3.)
- The checkpoint restart sites run before the first setup, which is
  `initialize()`, so they are unchanged. `initialize()`'s `is_init` guard stays:
  the DFT driver calls `initialize()` twice on one path (`dft/driver.cpp` setup
  and checkpoint branch), and the guard keeps the second call from discarding a
  restart density.

**2. Working state.** Move the geometry-derived fields into `WorkingState` with
its key; make the RI invalidation and the `_eri` reuse check the key instead of
coordinates and non-emptiness. Callers read through accessors. Logs identical.

Scoped 2026-12-12 on `a2/geometry-transition` (stage 1 applied); 2a and 2b done
2026-12-13. A key only
helps where a cache outlives the configuration it was built for, so the fields
divide by whether anything reuses them later:

| Field | Built by | Reused later by | Hazard today |
| --- | --- | --- | --- |
| `_overlap`, `_hcore` | `initialize` path (`hf_driver.cpp:801`), the transition, checkpoint load (`checkpoint.cpp:699`) | every SCF and property (94 + 49 references in 22 + 16 files) | none: rebuilt by every move |
| `_eri` | conventional SCF (`scf.cpp:272`) | post-HF whenever non-empty (`post_hf/integrals.cpp:30`, `fciqmc_driver.cpp:323`) | was keyed on non-emptiness; now `CacheKey` (2a) |
| `_symm_skeleton_eri` | each SCF loop, cleared first (`scf.cpp:664`, `:1267`, `:2086`) | the same SCF | none: built and used inside one SCF |
| SAO arrays | driver setup, Final Symmetry SCF | SCF, gated on `_use_sao_blocking` | none since stage 1: the transition drops them |
| `_integral_symmetry_ops` | `update_integral_symmetry`, at every one-electron rebuild | integrals | none |
| `_group_operations`, `_use_full_symmetry` | once at setup (`hf_driver.cpp:896`) | full-symmetry SCF when SAO blocking is on (`scf.cpp:665`, `:721`) | was live after a change of point group (2b); fixed: dropped by the transition, rebuilt with the SAO basis |
| RI caches (aux basis, `_ri_j2c`, `_ri_j3c`, factors, metric) | `ri_eri.cpp` only (11 writes) | every RI consumer (23 files with tests) | was keyed on `_standard` only; now the full `CacheKey` (2a) |

**2a. Value keys on the two reused caches.** A small `CacheKey` value (`coordinates`,
orbital basis name and type, working size; plus engine, `tol_eri` and the
integral-symmetry flag for `_eri`; plus aux basis name and path and `ri_lindep`
for RI) is stored with the cache when it is built and compared where it is
reused. `_ri_cache_geometry` and `ri_invalidate_if_geometry_moved` give way to
it. The attenuated factors already carry their own kernel and ω. The writers are
already confined (`scf.cpp`, `post_hf/integrals.cpp`, the transition and
`dft/driver.cpp:5466` for `_eri`; `ri_eri.cpp` for RI), so no field moves for
this. Gates: `ri_cache_invalidation.cpp` extended to aux basis, `ri_lindep`,
spherical mode, orbital basis and coordinates (each invalidates, an unchanged key
reuses); the same for `_eri` through the post-HF accessor; logs identical.

As implemented: `CacheKey` in `types.h`, with `Calculator::eri_cache_key()` and
`ri_cache_key()` building the current key. `build_conventional_eri` stores
`_eri_key`; `ensure_eri` releases a tensor whose key differs before building
afresh, and FCIQMC's "cached" label checks the key too.
`ri_invalidate_if_key_changed` replaces `ri_invalidate_if_geometry_moved` and
`_ri_cache_key` replaces `_ri_cache_geometry`. Tests: `working_state_rebuild`
changes each `_eri` component (coordinates, basis name, basis type, engine,
`tol_eri`, integral symmetry) and checks `ensure_eri` drops the stored tensor,
and that an unchanged key returns it; `ri_cache_invalidation` does the same for
the RI metric (aux basis, `ri_lindep`, orbital basis, basis type, coordinates).

**2b. The group-operations check.** Run an HF optimization with full symmetry on
(an Oh or D3h case that keeps its group) and one that changes group, and compare
the Final Symmetry SCF with a fresh symmetric single point at the optimized
geometry. If they differ, the Final Symmetry SCF rebuilds the group operations
(or switches full symmetry off). If they agree, the reason goes into this doc.

Result (2026-12-13), RHF/STO-3G, direct SCF, full symmetry on:

- **Same group** (NH3, C3v → C3v, `nh3_c3v_fullsym_geomopt_direct`): the Final
  Symmetry SCF and a fresh symmetric single point at the optimized geometry both
  give −55.4554197897 Eh. The reoriented frame is the same standard frame, so the
  setup's operations still applied.
- **Changed group** (CH4 stretched along one bond, C3v → Td): **a defect.** The
  Final Symmetry SCF kept the setup's six C3v operations in the Td frame and
  stopped at iteration 1 ("initial density is not symmetry-adapted, max
  |O P Oᵀ − P| = 7.4e-1"), so the run ended without its symmetric SCF. No wrong
  energy was published: the density check caught it.

Fix: the group operations are frame-bound like the SAO basis, so
`reset_sao_state` (called by the transition) drops them, and one function,
`enable_symmetry_blocking` in `hf_driver.cpp`, builds the SAO basis and the
operations at setup and in the Final Symmetry SCF. The CH4 run now reaches Td
with 24 operations at −39.7268636626 Eh, equal to a fresh symmetric single point
at the optimized geometry; the NH3 run is unchanged. Every symmetric optimization
log gains the one "Full Symmetry : N point-group operations enabled" line in its
Final Symmetry SCF.

Found alongside: the RI-JK refusal of full symmetry in `hf_driver.cpp` read
`_use_full_symmetry` before anything set it, so it never fired (since
`f7cb01fc`). RI-JK runs with symmetry kept the operations, which nothing used
(every SCF loop takes the fitted Fock first), and a direct RI-JK SCF still built
the exact full-symmetry skeleton ERI (1.0 MB on water / 6-31G*). RI-JK with
symmetry is a supported, gated workflow (`water_rhf_rijk_analytic_hessian_631gd_symm`),
so the refusal was deleted rather than revived, and `enable_symmetry_blocking`
does not build the operations under RI-JK. The RI-JK symmetric logs lose their
setup "Full Symmetry" line; the energy is unchanged. See
[RI_JK_ROUTINE.md](RI_JK_ROUTINE.md).

**2c. Grouping into `WorkingState`, deferred.** Moving every field behind
accessors touches about 300 references in some 40 source files and 19 test files
for compile-time enforcement of an ownership that 2a already makes safe at the two
reuse points. Revisit with A3, when the drivers that write these fields are split
up, or sooner if a third reused cache appears.

**3. Results.** Group the published results; the transition clears them, so a
failed or displaced run cannot publish the previous geometry's values. JSON reads
the results object. `MP2Result` stays as it is.

As implemented: `Calculator::Results` (`_results`) holds the SCF, dispersion,
solvation, correlation and correlated totals, the gradient, the Hessian and
vibrational results, the multipoles and the polarizability (152 references in 23
files renamed). `move_to_geometry` clears it. Three callers carry results across
on purpose:

- the Final Symmetry SCF, which moves to the same geometry in another frame: it
  keeps the optimization's results and its SCF replaces the SCF energy;
- `Freq::compute_hessian` and the DFT energy-FD gradient, which rerun their
  reference after the displacements: `Results::keep_properties_from` brings back
  the multipoles and polarizability the rerun does not recompute.

`run_scf_gradient`'s own correlated-energy reset is gone (the transition does
it). What changed in output: after imaginary-mode following, the JSON no longer
publishes the Hessian and frequencies of the starting geometry; after an HF
optimization without a Final Symmetry SCF, it would no longer publish the
starting geometry's dipole or polarizability (no gated case has one).

**4. Density provenance** (inside stage 1). A carried-over density records its
orbital basis, spherical mode, electron counts, multiplicity and frame; the
transition reuses it only when all match, and logs why it did not.

As implemented: `DataSCF::provenance` (`DensityProvenance`: basis name, basis
type, working size, electron count, multiplicity, restricted or not) is set
whenever the arrays are built, by `initialize()`, the transition and the
RHF→UHF stability promotion. The transition reuses the density only when the
stored provenance equals the new one and the matrices are square in the working
size; otherwise it logs a `Geometry Move :` warning and the caller falls back to
its own guess. No current workflow takes that branch. **The frame is not
recorded:** no caller reuses a density across a reorientation (the Final
Symmetry SCF starts fresh), and telling a rotation from a displacement needs a
frame identity that does not exist yet.

## Evidence (2026-12-13)

On `a2/geometry-transition`, macOS/GCC 15, sequentially on one build:

- **Logs.** The 161 gradient, optimization and frequency cases (322 runs, one and
  four threads; `build/a2-validation/record_logs.py`) against a baseline built
  from `ad05dfb9`, the commit before stage 1. Apart from timings, the only
  differences are the 2b lines: 11 symmetric optimizations gain the Final Symmetry
  SCF's "Full Symmetry" line, and `water_rhf_rijk_analytic_hessian_631gd_symm`
  loses its setup one. No energy, gradient or frequency line differs. Only the
  `*_rejected` cases exit non-zero, as in the baseline.
- **JSON** of the same runs: 232 files, 4 differ, all imaginary-mode following
  (`linear_water_imagfollow_{analytic,numerical}_sto3g`, both thread counts),
  which drop the starting geometry's Hessian and frequencies.
- **Build contracts** (built binding): pass. **CTests**: 102/102 at one and four
  threads. `planck-dh-workflow-runner`'s source-text assertions were updated to
  the transition (the cycle limit is resolved once, in `initialize`) and to
  `_results`. At four threads `planck-hessian-terms` and
  `planck-rys-box-invariance` timed out once (25–35× their one-thread times,
  during a stretch of host sleep); rerun alone, they pass in 230 and 95 s.
- **Core regressions**: 297/297 at one and at four threads. **MPI smoke**: 2/2.
- **Unit tests**: `working_state_rebuild` (the transition clears `_eri`, the SAO
  basis, the group operations, convergence and every published result; density
  reuse refused for an equal-size basis, another charge or multiplicity;
  the `_eri` key), `ri_cache_invalidation` (every RI key component).

Not measured: peak memory on a large conventional and an RI case (gate below),
and a failed SCF after a move (covered only by the clear-on-move test).

## Gates

Every stage, sequentially on one build:

- Full build, the real-tree contract check, CTests and core regressions at one
  and four threads, MPI smoke.
- Logs of the optimization, frequency and gradient cases (HF, DFT, MP2, PCM, RI,
  spherical, symmetry on and off) identical to the baseline, timings ignored:
  stages 1–4 do not change a number.
- Extend `tests/working_state_rebuild.cpp` and `tests/ri_cache_invalidation.cpp`
  to every key component: a change of each one invalidates, an unchanged key
  reuses.
- A transition test: after a move, no result of the previous geometry is
  readable, and a failed SCF publishes nothing.
- Density reuse: a basis of equal size, a different multiplicity and a rotated
  frame are each refused. (The rotated frame is not: the frame is not recorded,
  stage 4.)
- Peak memory on one large conventional and one RI case equal to the baseline
  (no new tensor copies).

No reference value or tolerance changes, except stage 0's JSON fields.

## Ruled out

- **Immutable configuration after parsing**, for now. Drivers write the options
  in a few places that would need their own owners first: `run_scf_gradient`
  saves and restores `_scf._guess`, DFT turns `_geometry._use_symm` off when a
  symmetry blocker fires, `set_scf_mode_auto` resolves `_mode`. Revisit after
  stage 3.
- **A revision counter for cache validity:** public fields bypass it.
- **Deep copies of `Calculator` per displacement** as the transition mechanism:
  copies the ERI and RI tensors.
- **A results subobject for its own sake:** stage 3 is justified by the stale-result and DH-JSON cases, not by
  shape.
- **Folding A3 in:** extracting SCF and response services out of the drivers is
  A3. The transition is the seam A3 will call; it does not move algorithms.
