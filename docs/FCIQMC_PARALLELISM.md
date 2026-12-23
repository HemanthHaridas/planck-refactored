# FCIQMC Parallel Propagation

Status lives in `vault/Status/Completion.md` and `vault/Status/Open Work.md`.

This document describes the production parallel propagation contract. The performance investigation, measurements, and open accuracy/scaling work are kept in [FCIQMC_SCALING_INVESTIGATION.md](FCIQMC_SCALING_INVESTIGATION.md). The earlier serial and first-threading experiments are historical context only; they are not the current implementation.

## Purpose and status

`correlation fciqmc` propagates one stochastic CI trajectory in parallel while preserving its fixed-seed trajectory bit-for-bit across supported OpenMP thread counts. This is a correctness requirement, not a benchmark convenience.

The current production representation is landed and validated:

- parents are assigned to 64 fixed bins by determinant hash;
- surviving parents skip the serial diagonal-cache lookup (`prepare_canonical_parents`, R2 diagonal prefill), so only newly occupied determinants query the diagonal callback before workers start;
- each parent receives a deterministic parent-keyed random stream;
- a bin has a private `SpawnAccumulator` and is the unit of OpenMP work;
- the next walker population is canonical: determinant-sorted contiguous storage (`CanonicalWalkerPopulation`), not a hash map;
- finalized bin streams are joined by a **level-parallel tagged pairwise merge** (`merge_finalized_spawn_bins_pairwise_parallel`, with `small_tree_entries = 4096` and `serial_pairs = 4` running the final small levels serially) that retains the ascending-bin floating-point association for every equal determinant.

On the representative HF/6-31G, 50k-walker fixture (Apple M3, pre-Nov-17 scaling sweep in `docs/FCIQMC_SCALING_INVESTIGATION.md`), R2 diagonal prefill plus the level-parallel pairwise merge runs in **122.92 s** median wall time at **8 threads** (3.23× speedup over 1 thread at 396.49 s, and 139.24 s at 4 threads) — superseding the earlier 182.431 s / 4-thread E1 baseline. **Use 8 OpenMP threads** for the HF/6-31G 50k fixture (and 4 threads for small-population fixtures like cached spherical Be, where the `small_tree_entries = 4096` serial-tail cutoff avoids OpenMP dispatch overhead); this is advice, not a runtime limit.

## Execution model

For one propagation step, let `D` be the current canonical population and `B = 64` the fixed bin count.

1. Walk the previous and current sorted populations together (`prepare_canonical_parents` in `src/post_hf/ci/spawn_accumulator.h`): surviving parents already have cached diagonals, newly occupied determinants go through the serial diagonal lookup, and all nonzero parents are binned into `hash(d) mod B` in their original order.
2. Derive each parent's `RandomSource` from `d` (`RandomSource::derive_parent(d)`), rather than consuming a shared bin-order stream. A parent's random decisions are therefore independent of container layout and visitation order.
3. Process bins in a static OpenMP loop. A bin appends its spawn/death changes into its own `SpawnAccumulator`, then sorts and folds them by determinant.
4. Merge the finalized streams in a fixed tagged pairwise tree via `merge_finalized_spawn_bins_pairwise_parallel` (`src/post_hf/ci/spawn_accumulator.h`, called from `src/post_hf/ci/fciqmc.cpp`). Each level runs its independent pair merges in parallel with OpenMP when `tagged_entries > 4096` or `next_count > 4`, and serially on the small tail otherwise. The tag is the original bin number, so contributions to equal determinants are summed in the exact same ascending-bin order as the sequential pairwise oracle (`merge_finalized_spawn_bins_pairwise`) and the heap-merge oracle.
5. Install the sorted result as `CanonicalWalkerPopulation`, compact exact zeroes and apply stochastic occupation rounding via `compress_with_l1_norm` (using a determinant-keyed `rounding_root->derive_parent(det)` stream), calculate the L1 population, update shift control, and sample the projected estimator.

The important distinction is that bins are a deterministic partition of **parents**, not a thread-local or child-hash partition. Threads may execute independent bins in a different physical order without changing a parent RNG stream or a final addition order.

## Code map

| Component | Responsibility |
|---|---|
| `src/post_hf/ci/fciqmc.{h,cpp}` | `CanonicalWalkerPopulation`, `compress_with_l1_norm`, parent RNG derivation, propagation, excitation generator |
| `src/post_hf/ci/spawn_accumulator.h` | `prepare_canonical_parents`, local `SpawnAccumulator` sort/fold, `merge_finalized_spawn_bins_pairwise_parallel` (production) and `merge_finalized_spawn_bins_pairwise` (sequential oracle) |
| `src/post_hf/fciqmc_driver.cpp` | Molecular driver, R2 diagonal prefill wiring, and profile output |
| `tests/fciqmc_walkers.cpp` | Raw trajectory, parent-order, canonical-owner, occupation-rounding, and sampler-oracle gates |
| `tests/fciqmc_accumulator.cpp` | Accumulator and merge-oracle gates (parallel vs sequential vs heap at raw-bit level) |
| `tests/run_fciqmc_scaling_profile.sh` | Strong-scaling ledger runner |
| `tests/run_fciqmc_cpu_profile.sh` | macOS CPU sampling runner |

## Invariants

### Parent streams, not traversal streams

Changing a container layout or OpenMP schedule must not decide which parent consumes which random number. `RandomSource::derive_parent(d)` is the boundary that enforces this (both for spawning and for occupation rounding in `compress_with_l1_norm`). Any proposal that restores a shared RNG stream needs a new proof of parent-order independence before it can be used.

### Canonical reduction order

Floating-point addition is not associative. The level-parallel pairwise merger must retain the exact canonical ascending-bin order for equal keys, not merely produce a close number. `merge_finalized_spawn_bins_pairwise_parallel` is checked against the sequential tree (`merge_finalized_spawn_bins_pairwise`) and the heap implementation at raw-bit level. Both oracles remain test-only; neither is the production path.

### Thread-count invariance

For a mechanical optimization, the walker population, shift, estimators, and caller RNG state must be bitwise unchanged at 1, 2, 4, and 8 threads (and at all supported thread counts in the scaling gate). Reproducibility across a fresh repeat is necessary but insufficient: it cannot reveal a schedule-dependent trajectory.

### Stochastic correctness remains separate

Threading cannot weaken sampler validation. The support, `p_gen`, frequency, exact-FCI statistical, initiator, occupation-rounding, and population-control tests remain required regardless of whether a candidate appears to preserve a fixed seed.

## Validation and measurement

Run the invariant executables after a propagation or sampler change:

```sh
build/planck-fciqmc-walkers
build/planck-fciqmc-accumulator
```

Then run the N2 S5 fixed-seed pair and the H2/N2/LiH statistical regression cases. For a throughput result, use the HF/6-31G 50k fixture with `tests/run_fciqmc_scaling_profile.sh`; retain complete logs and compare phase records, not only terminal wall time. A CPU `sample` identifies a candidate; it does not establish a speedup. At least three alternating measurements are required for a performance claim.

## What remains

Both the level-parallel tagged pairwise merge (`merge_finalized_spawn_bins_pairwise_parallel`, with the `small_tree_entries = 4096` serial-tail rule) and R2 diagonal prefill (`prepare_canonical_parents`) are landed. At 8 threads on HF/6-31G 50k, worker time is 41.90 s, merge time is 27.02 s, and prefill is 3.25 s.

Class-dispatch (E2, closed), bit-selection (E4, test-only), descriptor-cache, and shared-Hamiltonian changes remain deferred unless a new post-fix profile justifies them. The active FCIQMC follow-up is the accuracy and walker-count scan on Cr₂ CAS(12,13) / CAS(12,18) tracked in `docs/FCIQMC_SCALING_INVESTIGATION.md` and `vault/Status/Open Work.md`.

Replica throughput and active-space/frozen-core FCIQMC are capability tracks, not substitutions for this deterministic single-trajectory scaling contract.
