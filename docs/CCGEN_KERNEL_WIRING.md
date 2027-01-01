# ccgen Generated Kernel Wiring

Canonical status now lives in:

- `vault/Status/Completion.md`
- `vault/Status/Open Work.md`

This file answers a narrower architecture question:

**How does a generated CC kernel reach a runnable binary, and what does it cost?**

## Short answer

A ccgen-emitted kernel is split into a header and per-shard `.cpp` files
(`python/ccgen/emit/shard.py`), compiled into the static library
`planck_cc_generated`, and registered in `generated_kernel_registry.cpp`. Getting
a kernel *executed* is a separate problem from getting it *emitted*, and for a
long time the two were confused — kernels existed, compiled, and were never called.
Today all generated kernels enter `hartree-fock` and `planck-mpi` through the
registry (starting at rank 2 in every build, backing `ccsd(t)` and Λ-CCSD), B6
(`docs/CC_GENERATOR_MODES.md`) retired the two build flags whose historical
defaults silently produced wrong answers, and the determinant-space backstop binds
the hand-written path only.

## Where the logic lives

- `src/post_hf/cc/generated_kernel_registry.cpp` — the registry (includes generated headers only)
- `make_generated_rcc_kernels` / `make_generated_ucc_kernels` / `make_generated_lambda_kernels` (same file) — rank dispatch (RCC and UCC both floor at rank 2)
- `src/post_hf/cc/rccgen.cpp`, `src/post_hf/cc/uccgen.cpp`, `src/post_hf/cc/ccsd_t.cpp` — production entries
- `src/post_hf/cc/ccsdt.cpp:22` — backend selection
- `src/post_hf/cc/tensor_backend.cpp:243` — the backstop (hand-written path only)
- `python/ccgen/emit/shard.py` — header + per-shard TU splitter
- `CMakeLists.txt` (`ccgen-planck-kernels`, `planck_cc_generated`) — codegen invocation and sharded library build

## What invariants matter

### 1. The route from emitted file to running code

```
ccgen emit + shard.py  ->  planck_cc_generated (static lib)  ->  generated_kernel_registry.cpp  ->  solver harness
```

Generated artifacts enter a binary exclusively through `planck_cc_generated` and
the registry (`generated_kernel_registry.cpp` includes only the generated `.h`
headers, never the `.cpp` shards). The former rank-2/3 spin-orbital warm start
(`ccsd_spinorbital_warm_start.inc`) and the plain rank-3 TU that
`tensor_backend.cpp` used to `#include` were removed 2026-10-12 as unreachable.

| artifact (sharded in `planck_cc_generated`) | how it enters | reached by |
|---|---|---|
| `ccsd_arbitrary_planck_generated` (+ `lambda`, `density`, `ccsd_t`) | registry, emitted in **every build** (`make_generated_rcc_kernels` floors at rank 2) | `rccgen.cpp` / `ccsd_t.cpp` (`ccsd(t)`, `ccsd_gen`, Λ-CCSD, unrelaxed 1-RDM) |
| `ccsdt_arbitrary_planck_generated` (+ `lambda`, `density`) | registry, behind `PLANCK_CC_ARBITRARY_LOWER_RANKS=ON` | `rccgen.cpp` → arbitrary-order harness |
| `<method>_planck_generated` (rank ≥ 4; + `lambda`, `density`) | registry, behind `PLANCK_CC_MAXORDER` | `rccgen.cpp` → arbitrary-order harness |
| `<method>_ucc_planck_generated` (rank 2..`MAXORDER`; + `lambda`, `density`, `uccsd_t`) | registry, behind `PLANCK_CC_UCC=ON` | `uccgen.cpp` → arbitrary-order UCC harness / `uccsd(t)` |

Note: `ccsd_arbitrary_planck_generated` is emitted in **every** build (always with
derived dressing) and backs `ccsd(t)` as well as `ccsd_gen` and Λ-CCSD. Rank 3 requires
`-DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON` (otherwise `ccsdt` uses the hand-written
backends), and ranks ≥ 4 follow `PLANCK_CC_MAXORDER`.

Design rule:

- Do not assume an emitted TU is executed. Check which backend selection path
  actually calls its residual kernel (and check the routing marker in the log)
  before trusting a change to it.

### 2. Check the build cache before the code

Current CMake/runtime knobs (post-B6, `docs/CC_GENERATOR_MODES.md`):

| flag | gates | default |
|---|---|---|
| `PLANCK_CC_MAXORDER` | highest excitation rank emitted (`2..6`) | `3` |
| `PLANCK_CC_ARBITRARY_LOWER_RANKS` | enables generated rank-3 arbitrary-order RCC + Λ/density | `OFF` |
| `PLANCK_CC_UCC` | second emit pass for spin-resolved UCC + Λ/density + UCCSD(T) | `OFF` |
| `PLANCK_CC_DRESS_OPERATORS` | enables derived dressing for rank ≥ 3 RCC/UCC (rank-2 and Λ/density always use derived dressing) | `OFF` |
| `PLANCK_CC_ENGINE` | equation engine (`diagram` or `wick`) | `diagram` |
| `PLANCK_CC_OMP_COLLAPSE` | OpenMP `collapse(N)` depth on residual and builder nests (`0` disables) | `3` |
| `PLANCK_EIGEN_BLAS` | routes Eigen matrix products (including `cc_gemm_contract`) to BLAS | `ON` |
| `PLANCK_RCCSDT_BACKEND` (env) | `determinant` / `tensor` / `optimized` at run time | — |

**Two retired flags previously produced silent wrong answers** because their
historical defaults preserved defective behaviour:

- `PLANCK_CC_SPIN_ADAPT=OFF` emitted unadapted spin-orbital algebra that was ~4×
  wrong (`CCGEN_SPIN_ADAPT_DEFAULT.md`).
- `PLANCK_CC_DRESSING` defaulted to the retired `recognized` route, leaving the
  derivation route unreachable from CMake (`CCGEN_WIRING_THE_DERIVATION_ROUTE.md`).

B6 (`docs/CC_GENERATOR_MODES.md`) removed both as configurable CMake options:
spatial RCC is now mandatory (`PLANCK_CC_SPIN_ADAPT=1` is a constant compile
definition; passing `PLANCK_CC_SPIN_ADAPT=OFF` or `PLANCK_CC_DRESSING=recognized`
fails before `project()`), and `PLANCK_CC_DRESS_OPERATORS` selects derived
dressing exclusively.

Design rule:

- Before debugging a suspiciously wrong generated-kernel result, `grep '^PLANCK_CC'
  <build>/CMakeCache.txt` and diff it against a known-good tree. Two separate
  investigations lost days to a flag nobody had verified.

### 3. The determinant backstop binds the hand-written path only

`choose_determinant_backstop` (`tensor_backend.cpp:243`) routes any case with
`nso <= 16 && ndet <= 10000` to the determinant-space teaching backstop, which
**calls no generated code at all**. Of the CC regression cases, most land there.

For a long time `ch4_rccsdt_sto3g` was the only case above the threshold — and
it *asserts* `kernels=hand-optimized`, so it was green for its entire life while
never executing the generated kernel it was added to protect.

**Corrected 2026-08-26:** the backstop binds the **hand-written** path only.
`PLANCK_RCCSDT_BACKEND=optimized` routes through `rccgen.cpp` to the
arbitrary-order harness, which never consults it. So a small case *can* exercise
the generated route — `lih_rccsdt_generated_sto3g` (nso=12, ndet=495) does, in
5 s against CH4's ~250 s.

Design rule:

- Several ccgen documents still record the `nso > 16 || ndet > 10000` requirement as universal; it
  is not. When adding a new generated-route regression case, check which backend it will use before
  applying that constraint.

### 4. Two measurement sets from different harnesses are not comparable

**Generated vs hand-written** (`CCGEN_GENERATED_CC_COST.md`, six-point ladder,
isolated triples residual) and **undressed vs derivation-dressed**
(`CCGEN_WIRING_THE_DERIVATION_ROUTE.md`, end-to-end solve) measure different things — one an
isolated residual evaluation on a designed ladder, the other end-to-end solve time on two systems,
one of them off that ladder.

Design rule:

- Do not combine these two measurement sets into a single ratio. The scaling ladder has not yet
  been re-run under dressing, and until it is, the two numbers must be quoted separately.

## What was measured

**Generated vs hand-written (`docs/CCGEN_GENERATED_CC_COST.md`):** the early
undressed isolated-kernel ladder showed a 21.8×–50.1× scaling defect, and the
first end-to-end derived-dressing measurement cut CH4 from 104.56 s to 28.94 s.
Eleven emitter and accessor fixes subsequently closed the entire gap (inlined
accessors, derived dressing, per-kernel `ops` structs, unconditional transpose
merging, OpenMP `collapse(3)` on residuals and builders, `EMIT_FINGERPRINTS = ()`,
triples symmetry folding, factored builder bodies, and `ConstFixedRankView<N>`):

- **CH4/STO-3G:** generated RCCSDT dropped from **103.86 s** (undressed, 1t) to
  **0.30 s (1 thread) / 0.28 s (4 threads)** against the hand-written **0.24 s**.
- **Eight-rung ladder (CH4/STO-3G through H2O/6-31G* and C2H6/STO-3G):** at 4
  threads the generated route **beats the hand-written solver wall-clock on 7 of 8
  rungs** (1.5–4.2× faster from HF/6-31G upward); on 1 thread it sits at 1.4–2.3×
  per iteration with a nearly flat `o^0.38 · v^−0.32` ratio — no scaling defect
  remains.

**Sharded compilation (`planck_cc_generated`).** The registry used to `#include`
every generated file into a single `-O1` mega-TU (~76 MB of source at rank 4 with
UCC, exceeding 8 GiB of RAM). Each generated file is now split by
`python/ccgen/emit/shard.py` into a header `<stem>.h` and shards
`<stem>_s0.cpp … _s<N-1>.cpp` (~1.4 MB per shard, ~1.31 GB peak compile memory at
`-O1`), compiled once into the static library `planck_cc_generated` and linked into
both `hartree-fock` and `planck-mpi`. `generated_kernel_registry.cpp` includes only
the headers. Build with `make -j4` to keep peak memory near ~5 GB.

## What was built (benchmarking infrastructure)

There is no `benchmark_generated_kernels.py`, and the scope that proposed one is
retired. What replaced it, and works:

- **`run_regressions.py` with `requires_build_option`** — cases declare the
  genuine opt-in flags they need (`PLANCK_CC_ARBITRARY_LOWER_RANKS`,
  `PLANCK_CC_UCC`, etc.) and SKIP rather than fail elsewhere. In B6,
  `run_regressions.py` was updated to reject obsolete `PLANCK_CC_SPIN_ADAPT` gates.
- **Per-iteration timers in the generated solver** — `rccgen.cpp` / `solver_arbitrary.cpp`
  print per-iteration `t=` timings directly in the run log (used for the eight-rung
  ladder in `docs/CCGEN_GENERATED_CC_COST.md`). The former `PLANCK_CC_T3_TIME`
  probe and `PLANCK_CC_FIXTURE_DIR` probe have both been removed from the codebase.

A driver script would have added a fourth harness over mechanisms that already work.
The gap it was meant to fill — *nothing proves the generated path ran* — was
closed by gates that assert the routing line instead.

## Validation strategy that should remain in place

- `run_regressions.py`'s `requires_build_option` on every case that depends on an
  opt-in `PLANCK_CC_*` flag
- Gates asserting the routing line (which backend/kernel actually ran), not just the final energy
- Per-iteration timing comparisons on the eight-rung ladder (`docs/CCGEN_GENERATED_CC_COST.md`)

## Related but separate outcome: adjacent documents

| doc | question |
|---|---|
| `CC_GENERATOR_MODES.md` | B6 supported CMake/Python configuration contract and retired switches |
| `CCGEN_SPIN_ADAPT_DEFAULT.md` | why a build flag made the kernel look broken |
| `CCGEN_WIRING_THE_DERIVATION_ROUTE.md` | how derived dressing reaches production, and the defect that exposed |
| `CCGEN_GENERATED_CC_COST.md` | why generated was slower than hand-written, and the eleven fixes that closed it |
| `CCGEN_GCC_TO_UCC_BRIDGE.md` | how adapted terms become runtime tensors |
