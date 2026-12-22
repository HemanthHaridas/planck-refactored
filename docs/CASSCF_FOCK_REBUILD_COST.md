# Why don't direct or cached Fock builds speed up CASSCF on a large basis?

Answered 2026-10-16; updated for the subsequent `OccupiedHalfTransform` rewrite (`docs/CASSCF_PERFORMANCE.md`). Status lives in `vault/Status/Completion.md` and `vault/Status/Open Work.md`.

This file answers one architecture question:

**SA-CASSCF on a g-shell basis (water/cc-pVQZ) was unrunnable. Would building the inactive and active Fock matrices directly from shell-pair ERIs, or caching the inactive Fock across candidate evaluations, fix it?**

## Answer

No. Direct Fock builds and naive inactive-Fock caching are both dead ends, for two separate reasons:

1. **Direct Fock is strictly slower than contracting a cached ERI tensor.** When the AO ERI tensor is built once (`ensure_eri`), contracting against it is cache-friendly and fast; recomputing shell-pair integrals directly on every candidate evaluation was measured **1.9×, 2.8×, and 4.1× slower** on STO-3G, 6-31G, and cc-pVDZ.
2. **Naive inactive-Fock caching has no stable key.** Core orbitals drift too much between consecutive candidate evaluations (`‖C_prevᵀ C_core − I‖_F ≈ 0.65–0.73` across step scales, roots, and probe directions) for a simple cache to hit.

**What actually solved each problem:**

- **The cc-pVQZ memory ceiling** (the one-time ~1.4 GB AO ERI tensor) is solved by **RI** (`mp2_use_ri`), which routes every ERI-dependent piece of the CASSCF evaluation through RI so the AO ERI tensor is never materialized (`src/post_hf/casscf/casscf.cpp`).
- **The per-evaluation time cost on the exact-ERI path** was later solved by the `OccupiedHalfTransform` rewrite and exact CI-relaxed Newton solver (`docs/CASSCF_PERFORMANCE.md`). On the exact path, `evaluate` no longer calls `O(n_AO⁴)` `build_inactive_fock_mo` / `ObaraSaika::_compute_fock_rhf`: it builds one `OccupiedHalfTransform` (`build_occupied_half_transform`) per evaluation and computes `F_I_mo`, `F_A_mo`, `(tu|vw)`, and `(pu|vw)` via `O(nb³)` contractions (`occupied_two_electron_ao`, `transform_occupied_half`), cutting water CAS(4,4)/cc-pVDZ from the historical **17.1 s** (13.4 s at 4 threads) baseline down to **0.177 s**. Only the RI path (`mp2_use_ri`) still calls `build_inactive_fock_mo` and `build_active_fock_mo` inside `evaluate`.

The original investigation surfaced while gating the Rys shell-quartet hoist (`docs/SHELLPAIR_GRANULARITY_HANDOFF.md`). The cc-pVQZ SA-CASSCF gate it planned (>15 min, no macroiteration completed) was dropped in favour of the integral-level gate `ne_rhf_ccpvqz_highL_engine_os_vs_rys`.

## Where the logic lives

- `src/post_hf/casscf/casscf.cpp` — the MCSCF `evaluate` lambda: exact path builds `OccupiedHalfTransform` (`build_occupied_half_transform`) and evaluates `F_I_mo` / `F_A_mo` via `occupied_two_electron_ao`; RI path (`mp2_use_ri`) calls `build_inactive_fock_mo` and `build_active_fock_mo`; `use_numeric_newton_debug` (`as.mcscf_debug_numeric_newton`) gates the debug-only finite-difference Newton fallback.
- `src/post_hf/casscf/orbital.{h,cpp}` — `OccupiedHalfTransform`, `build_occupied_half_transform`, `occupied_two_electron_ao`, `transform_occupied_half`, and `build_inactive_fock_mo`.
- `HartreeFock::Correlation::ensure_eri` — the one-time AO ERI tensor build (exact path only).
- `docs/CASSCF_PERFORMANCE.md` — the exact CI-relaxed Hessian and `OccupiedHalfTransform` design that brought cc-pVDZ from 13.4 s to 0.177 s.

## What was found (historical levers A, B, C)

### Lever A: direct Fock, attempted and reverted

At the time of this investigation (2026-10-16, before `OccupiedHalfTransform`), `evaluate` called `build_inactive_fock_mo` / `ObaraSaika::_compute_fock_rhf(eri, D, nbasis)` — a dense `O(n_AO⁴)` contraction against the one-time AO ERI tensor (`ensure_eri`). The hypothesis was that building the inactive/active Fock directly from shell-pair ERIs (tensor-free) would beat that per-`evaluate` contraction. It was implemented (A0 seam + equivalence gate, A1 inactive Fock wired in Cartesian mode), passed all 10 CASSCF cases (matching `J − ½K` to ≤1.8e-15), then benchmarked and reverted because it is strictly slower:

**Historical benchmark (water CAS(4,4), direct vs cached-tensor inactive Fock, 2026-10-16):**

| basis | AOs | direct | cached tensor | direct/tensor |
|---|---:|---:|---:|---:|
| STO-3G | 7 | 0.62 s | 0.32 s | 1.9× slower |
| 6-31G | 13 | 4.01 s | 1.42 s | 2.8× slower |
| cc-pVDZ | 25 | 70.8 s | 17.1 s | 4.1× slower |

*(For reference, after the `OccupiedHalfTransform` and exact CI-relaxed Hessian rewrite in `docs/CASSCF_PERFORMANCE.md`, water CAS(4,4)/cc-pVDZ runs in **0.177 s** at 4 threads.)*

**Why the premise was wrong.** The cached tensor `eri` is built once (`ensure_eri`) and contracted repeatedly; the direct path re-runs the full shell-quartet integral machinery on every `evaluate` call, paying the integral cost repeatedly instead of amortizing it. Recompute-each-time only beats reuse-cached when the tensor cannot be held in memory at all. The 1.4 GB at cc-pVQZ is a memory ceiling, and the answer to a memory ceiling is RI (`mp2_use_ri`), not a direct rebuild.

**The A2 detour (also reverted, instructive).** Before the speed benchmark, routing the active Fock direct (A2) flipped the basin-sensitive STO-3G uphill SA-2 canary (`-74.7877864784` → the other valid stationary point `-74.7751377977`), via the then-active `numeric-newton` finite-difference Hessian amplifying the ~1e-15 contraction-order difference by `/2ε`. Not a bug (bit-identical across reruns and threads); a fundamental direct-vs-tensor summation-order difference unfixable without bit-matching.

### Lever B: cache the inactive Fock, premise disproven

The idea was that the inactive-core Fock depends only on the core orbitals, which were assumed to move far less than full `C`, so it could be reused across candidate evaluations. Measured on water CAS(4,4)/6-31G (under the pre-`OccupiedHalfTransform` optimizer): 1,913 `_compute_fock_rhf` builds with core-column drift `‖C_prevᵀ C_core − I‖_F ≈ 0.65–0.73` between *consecutive* calls. The redundancy was structural (step scales, roots, and probe directions within one macroiteration), not incremental — no stable cache key existed. Reusing a stale accepted-macro `F_I_ao` across candidates would be an approximation, not a refactor.

### Lever C: trim the optimizer cascade, done

Per-root candidate steps were removed after a suite-wide sweep showed they never won a merit selection. Single-pair escape probes were kept. `numeric-newton` was kept at the time because the coupled orbital-CI Hessian was still missing two terms; once exact CI-relaxed coupling landed (`docs/CASSCF_PERFORMANCE.md`), `numeric-newton` was demoted to debug-only (`use_numeric_newton_debug`, controlled by `mcscf_debug_numeric_newton` in `src/post_hf/casscf/casscf.cpp`).

## What invariants matter

### 1. A cached-tensor contraction is not the same cost class as recomputing integrals

Recomputing shell-quartet ERIs directly per evaluation is strictly slower than contracting a cached tensor (or an `O(nb³)` half-transform of it). Only a memory ceiling justifies dropping the tensor, and RI (`mp2_use_ri`) is the right lever for that.

Design rule:

- Before proposing to "avoid rebuilding the Fock," check whether the expensive step is the integral build (paid once) or the contraction (paid per call). Direct/RI addresses the former; half-transforms (`OccupiedHalfTransform`) and fewer optimizer evaluations address the latter.

### 2. A caching lever needs a stable key, not just a hypothesis about physical drift

Lever B assumed core orbitals barely move across candidate evaluations, but direct measurement showed consecutive-call drift of `0.65–0.73`.

Design rule:

- Before implementing a cache, measure the actual drift between consecutive calls on the real candidate-search pattern, not on an idealized "orbitals barely move" assumption.

### 3. A basin change on the SA-2 uphill canary is not automatically a bug

Routing the active Fock through a different contraction order (the A2 detour) flipped the basin-sensitive STO-3G uphill SA-2 canary to a different valid stationary point, bit-identically across reruns and threads, because finite-difference amplification magnified a ~1e-15 difference.

Design rule:

- When a ~1e-15 numerical change flips which stationary point a basin-sensitive case lands on, check whether it is amplification of a real saddle/basin sensitivity rather than nondeterminism, and verify against the SA-2 canary suite (`water_casscf_sa2_sto3g_sad_guess{,_uphill}`).

## Validation strategy that should remain in place

- `ne_rhf_ccpvqz_highL_engine_os_vs_rys` — OS == Rys == Auto SCF energy on g shells (~14 s); the integral-level gate that replaced the unrunnable cc-pVQZ SA-CASSCF gate
- The SA-2 CASSCF regressions, especially `water_casscf_sa2_sto3g_sad_guess_uphill`, as the basin-sensitivity canary for any change to Fock-build order inside MCSCF
- `planck-casscf-internal` — verifies `occupied_two_electron_ao` against dense Fock builds to `2.8e-15` (`docs/CASSCF_PERFORMANCE.md`)
