# Who should own a calculation's state, and how should it move to a new geometry?

A2 in [the infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md). Done and
open work are tracked in [Open Work](../vault/Status/Open%20Work.md). The
[Calculator note](CALCULATOR_REFACTOR_SCOPE.md) explains why `Calculator` is one
flat aggregate; its teaching rationale no longer constrains the design, but its
classification of fields still holds.

## Status (2026-12-12)

Stage 0 implemented; the rest scoped. Measured on `a1/fock-build` (`cd7e8885`).

| Stage | What it does | State |
| --- | --- | --- |
| 0 | Fix the double-hybrid JSON energies | implemented and locally qualified, `c1bb8391` on `a2/dh-json-energies` |
| 1 | One geometry transition, replacing five hand-written sequences | proposed |
| 2 | A working-state owner with a full cache identity | proposed; after 1 |
| 3 | Published results, reset by the transition | proposed; after 1 |
| 4 | Density reuse checked by provenance, not dimensions | proposed; inside 1 |
| — | Immutable configuration after parsing | not proposed (see [Ruled out](#ruled-out)) |

Stage 0 lands on its own, ahead of the rest of A2 (decided 2026-12-12).

**Decision needed:** the order of stages 1–4 below.

## Answer in brief

`Calculator` stays the root object that the parser fills and the drivers pass
around. What changes is who may change its derived state, and when:

1. **One transition function moves a calculation to a new geometry or basis.**
   It re-reads the basis, rebuilds the working state, recomputes nuclear
   repulsion, resets the SCF state and results, and drops every cache that the
   move invalidates. Optimization, frequencies, the post-optimization symmetry
   SCF and the DFT displaced-geometry paths call it instead of repeating the
   sequence.
2. **Geometry-derived state has one owner, keyed by its full identity.** `_overlap`,
   `_hcore`, `_eri`, the full-symmetry skeleton, the SAO and group operations and
   the RI caches move into a `WorkingState` that is mutated only through its
   build and invalidate functions. Its key holds every dependency: coordinates,
   orbital basis, spherical mode, auxiliary basis, `ri_lindep`, symmetry mode.
3. **Results are published, not accumulated.** Energies, gradients and properties
   that a run reports live in one results object that the transition clears and
   the drivers fill. JSON and the log read the same values.

Stages 1, 2 and 3 are behaviour-neutral refactors with bitwise-identical logs.
Stage 0 corrected two JSON fields for double hybrids.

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

**0. DH JSON energies** (done, `c1bb8391`). `Result` records the scaled PT2 it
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

**2. Working state.** Move the geometry-derived fields into `WorkingState` with
its key; make the RI invalidation and the `_eri` reuse check the key instead of
coordinates and non-emptiness. Callers read through accessors. Logs identical.

**3. Results.** Group the published results; the transition clears them, so a
failed or displaced run cannot publish the previous geometry's values. JSON reads
the results object. `MP2Result` stays as it is.

**4. Density provenance** (inside stage 1). A carried-over density records its
orbital basis, spherical mode, electron counts, multiplicity and frame; the
transition reuses it only when all match, and logs why it did not.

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
  frame are each refused.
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
- **A results subobject for its own sake** (the Calculator note's weakest
  option): stage 3 is justified by the stale-result and DH-JSON cases, not by
  shape.
- **Folding A3 in:** extracting SCF and response services out of the drivers is
  A3. The transition is the seam A3 will call; it does not move algorithms.
