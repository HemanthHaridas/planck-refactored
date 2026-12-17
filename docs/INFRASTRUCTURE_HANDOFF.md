# Infrastructure audit: remaining work, ordered by dependency

Handoff, 2026-12-17. Holds the order of the work left in
[the audit](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md) and the state of its branches.
The answer docs hold the design, measurements and ruled-out routes. Delete this
file once the steps below are done or moved into their docs. Status of record
stays in `vault/Status/`.

## Branches

| Branch | Base | State |
| --- | --- | --- |
| `devel` | — | `832bf3c3`, `paper`'s merge (#235); protected (below) |
| `paper` | S5's head `c69f7205` | merged as #235 (2026-12-17), 27 commits; the remote branch is still there, delete it |
| `a3/s6` | `devel` at `832bf3c3` | the second re-audit's docs; S6 goes on top (step 3) |

**Branch protection on `devel`** (applied 2026-12-14): required checks are
Python contracts and generator oracles, Generated UCC compiler checks,
Unlicensed C++ (OpenMP=ON) and (OpenMP=OFF), both licensed builds and Licensed
validation; admins exempt; PRs need not be up to date
([CI.md](CI.md#required-checks-and-fork-pull-requests)). A PR whose last run
predates a required check has to run again: `gh pr update-branch <n>` starts it.
Never base a PR on a branch that is deleted on merge: GitHub closes it instead
of retargeting it (S4's first PR, #232).

Merged branches and their worktrees are deleted. `docs/ccgen-optimization-notes`
(#206) is open and outside this work; `main` is kept.

## Open work, in dependency order

Each step lists what it waits on. Steps without a dependency on one another are
marked independent and can run in any gap.

1. **Qualify `paper` (R2, R3).** Done locally, 2026-12-16, on `8724fd7b`
   (the later commits are docs only).
   - Investigations 8–12 (RCCSD, the RCCSDT tensor backend, DH-PT2 XC-II, AO
     grid, CI sigma) and the SCF commit `265881ce` had seen targeted tests and
     the smoke suite only.
   - The CI sigma sign error of investigation 12 (`6a062b19`, fixed in
     `da6e3379`) is caught by `o2_fci_rohf_sto3g`, in `core`. With the sign
     reverted it gives -147.9333456435 against -147.7441885782. It has 1,200
     determinants (9α/7β in 10 orbitals), so the CI runs on the direct sigma
     path, which only handles spaces of more than 500 determinants; its seven beta holes
     give same-spin doubles. Every other `core` FCI/CASSCF case passes the
     mutant: their spaces are dense (water FCI/STO-3G, 441) or the CAS(4,4)
     family. The error passed because only smoke ran, not because `core` lacked
     a case. No case added.
   - Gate, all on fresh binaries:
     - full build of all three binaries;
     - 105 CTests, the build contracts and the four validation targets included.
       104 pass; `planck-regression-extended` fails only the known
       `water_rccsdt_sto3g` and `ch4_rccsdt_sto3g` routing defect. Its
       `water16_rhf_631g_auto_direct_mpi_scale` failure was a stale
       `planck-mpi`, and the case passes after the rebuild;
     - strict Python: 247/247, no skips;
     - core 305/305 at one and at four threads;
     - all 26 MPI cases, one `--case` at a time;
     - the extended suite (423 cases: FCI, CASSCF, RASSCF, FCIQMC and CC
       included), with only the two RCCSDT failures above.

     No regression reference moved.
2. **Merge `paper`.** Done, 2026-12-17: #235, green hosted run on `d6219ba4`.
   Nine commits landed after the qualification of step 1; see the second
   re-audit below (R10–R12).
   - **R11 is open and comes before S6's baseline:** restore `atol 0` on
     `water_casscf44_c1_ccpvdz_threads4` once its Linux nondeterminism is
     found.
   - R10 and R12 are independent.
3. **A3 S6, capabilities** (`validate_*`, `initialize_functionals`,
   `resolve_functional_id` to `dft/capabilities.{h,cpp}`). Waits on 2.
   - `a3/s6` is reset to `devel`; its PR carries S6 and the re-audit docs.
   - New log-gate baseline (R4): the S1 binaries in `build/MinSizeRel/` predate
     `paper`, whose iteration traces (the incremental-Fock final check), last
     digits (BLAS-routed contractions, `omp simd` in the OS Fock) and `<S^2>`
     lines differ. Record "before" from `devel` after step 2, in a fresh
     `build/<config>/`.
   - Gate: the scope's common gate (G) and every DFT `*_rejected` case with its
     message unchanged ([DRIVER_SERVICES_SCOPE.md](DRIVER_SERVICES_SCOPE.md)).
4. **A3 S7, reporting** to `dft/report.{h,cpp}`, reading `Calculator::Results`;
   it takes over the root and UV-Vis printing S5 left in `tddft.cpp` and
   `log_stability_report`. Waits on 3. Gate: the log gate, byte-identical.
5. **A3 S8**, `driver.cpp` reduced to the workflow sequencing (about 500 lines).
   Waits on 4. Gate: no numerical algorithm left in the file.
6. **A3 H1**, `HartreeFock::Driver::run` into phase functions in the same file.
   Waits on 5 (the HF steps follow the DFT pattern). Gate: the log gate on every
   HF case.
7. **A3 H2**, the HF capability gates to `scf/capabilities.{h,cpp}` beside S6's.
   Waits on 6. Gate: every HF `*_rejected` case.
8. **B2, capability representation.** Waits on 3 and 7: typed requests and
   shared predicates built on both capability services. Inventory the accepted
   and rejected combinations first.
9. **A3 H3**, the post-HF dispatch to `post_hf/dispatch.{h,cpp}`. Waits on 6.
   Gate: the MP2, CC, CASSCF and FCI cases.
10. **A3 H4**, HF reporting beside S7's. Waits on 4 and 6. Gate: the log gate.
11. **A3 R**, namespaces: the lower layers leave `DFT::Driver`. Waits on 5 and
    10 (nothing else moving). Build only.
12. **After A3** (waits on 11):
    - **A2 2c, the `WorkingState` grouping** (~300 references), now that S2 and
      S3 own the fields they write; sooner if a third reused cache appears (the
      Becke cache of R8 does not count: one cache, one function).
    - **Immutable configuration**
      ([CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md#ruled-out)).
    - **Merging the RKS/UKS SCF loops**, sharing convergence with the HF SCF, and
      the RHF/UHF/ROHF final-check bodies R6 left per loop: one algorithm
      change with its own scope and numerical gates.
13. **B1, tensor layout and spin types**, with whichever of steps 3–10 first
    touches CPHF/TDDFT packing or the CC references; otherwise after 12.

**Independent, any time:**

- **B8, structured results** from `Calculator::Results`. It inherits from R7 the
  older `_cas_*` fields on `Calculator` (the checkpoint reads them) and the
  non-finite policy of `num` in `results_json.h`.
- **B7, runtime provisioning.**
- **The A4 follow-up:** public tensor fields, raw-pointer view lifetimes.
- **B5's leftover:** a real fork PR, which needs a second GitHub account.
- **The frame in `DensityProvenance`:** when a caller first reuses a density
  across a reorientation; none does today.

## Re-audit of `paper` (2026-12-16)

Audited at `da6e3379`. `driver.cpp` and the A3 files were untouched apart from
`tddft.cpp` (batched `apply_batch`), so S6–S8 stand as scoped. The nine commits
change numerics and output across SCF, integrals, DFT, MP2, CC and CI
(`docs/OPTIMIZATION_INVESTIGATIONS.md`) and add `<S^2>` lines, JSON fields and
four C++ and two PySCF validation targets. The configured build contracts pass.

| Item | Finding | Resolution |
| --- | --- | --- |
| R1 (C6) | The three new XC-II grid loops in [dh_pt2_gradient.cpp](../src/dft/dh_pt2_gradient.cpp) summed per-thread partials, so the RKS DH gradient changed with `OMP_NUM_THREADS` (C1 H2O2 B2PLYP/STO-3G: up to 1.2e-16 Ha/Bohr at 1/3/4 threads) | `d365e0b7`: `sum_points_fixed_order` sums 256-point blocks in block order; the precomputed GEMMs and the parallel loop stay (4.28 s against 4.51 s at four threads). `2d2b0a9d`: `planck-dft-xc-gradient-threads` runs the three builders at 1/2/3/4/8 threads and fails on every term against the old loops (2–5e-16). The UKS DH path never reached these loops |
| R2, R3 | Full qualification never ran on the final tree; the CI sign error passed smoke | done (step 1): the full gate passes; `o2_fci_rohf_sto3g` in `core` catches the sign error |
| R4 | The S1 log-gate binaries predate `paper` | step 3 records a new baseline |
| R5 (A1) | The four validation targets sat inside `if(BUILD_TESTING AND Python3_Interpreter_FOUND)`; `planck-boys-validation` was outside every contract | `872c04cd`: moved to `BUILD_TESTING`; `planck-boys-validation` in the isolation contract beside `planck-boys-vec`. `planck-cc-residual-validation` still compiles eight executable-owned CC/CI/CASSCF sources, accepted until the CC drivers get a library |
| R6 | The final full-build check appeared three times in [scf.cpp](../src/scf/scf.cpp) | `1feea60a`: the trigger is `IncrementalFock::begin_final_verify`; the policy and its documented constants were already there. The rebuild bodies stay per loop (step 12). SCF screening test and the direct RHF/UHF/ROHF cases pass |
| R7 (A2) | The new `<S^2>` fields lived on `Calculator`, not cleared by a move; the JSON was gated on `_cas_nat_occ`, which a checkpoint restores | `a21237d4`: `Results::{cas_spin_s2, have_cas_spin_s2, cas_root_spin_s2, fci_root_spin_s2}`; JSON gated on `have_cas_spin_s2`. The rest goes to B8 |
| R8 (A2) | A value-keyed `thread_local` pair-geometry cache in the Becke derivative ([dft_gradient.cpp](../src/dft/dft_gradient.cpp)) | correct as written; `52502671` checks it at two geometries in turn, and without the coordinate key the second misses by 0.077 |
| R9 | Open Work said the hand-written `tensor_backend.cpp` has no OpenMP | corrected: the dressed triples residual is threaded |

## Second re-audit, after the merge (2026-12-17)

Audited `8724fd7b..d6219ba4`, the nine commits after step 1's qualification:
ERI kernels (`fused_fock.h`, `hgp_block_eri.h`, `low_l_eri.h`), shell-pair
prototypes, `transform_eri` (Q1 slab GEMM, shared-bra variant), RMP2/UMP2, a
CASSCF race, the `tensor_backend` triples, and CI's `OPENBLAS_NUM_THREADS=1`.
`dft/driver.cpp` and the A3 files are untouched, so S6–S8 stand as scoped.
Hosted CI on the merged head is green, core suite included.

| Item | Finding | Resolution |
| --- | --- | --- |
| R10 (C6) | [mp2_rmp2.cpp](../src/post_hf/mp2_rmp2.cpp) and [mp2_ump2.cpp](../src/post_hf/mp2_ump2.cpp) sum the pair energies with `omp parallel for reduction(+ : …)` (three loops), so the MP2 energy depends on the thread count in its last bits. Printed energies agree at 1/3/4/8 threads (HI def2-SVP RMP2) | open: per-pair partials into an array, summed in pair order (as `d365e0b7`) |
| R11 (C6) | `d6219ba4` relaxed `water_casscf44_c1_ccpvdz_threads4` from `atol 0` to `5e-10` as "1-ULP rounding". It is not 1 ULP: hosted Linux printed -76.0781256226 against -76.0781256225, and intermittently: `8724fd7b` passed, `b6a3da6b` (docs only, same code) failed, as did `dbacb0e7`, `7ce9b3d6` and `af282c20`–`317d2850`; `b5536b8b` passed. The `G_CI` race fixed in `7ce9b3d6` was a real race but not this one, and `OPENBLAS_NUM_THREADS=1` did not stop it. The gate held from 2026-11-01 until `paper`. Not reproduced on macOS: twelve runs at 1 and 4 threads are identical | open: reproduce on Linux (libgomp, OpenBLAS), with `paper`'s first commits `5d44c3c8`/`f3bf7041`/`6a062b19` as suspects; then restore `atol 0` |
| R12 | [types.h](../src/base/types.h) `ShellPair` holds two copies of the primitive-pair loop and the 1e-24 cutoff (legacy constructor and the prototype one, `0381a8eb`). The prototype also rounds `coeff_product` in a different order, so pairs are no longer bitwise legacy; no reference moved | open: the legacy constructor as `from_prototype(build_shell_prototype(…))`, one loop |
| — | The exchange placement in the dense fused Fock was transposed (`O[d,b]` → `O[b,d]`) | correct: every dense output is symmetrized before return |
| — | Six new parallel loops in `tensor_backend.cpp` | correct: each writes its own elements, no reduction |

## Done

| Item | PRs | Record |
| --- | --- | --- |
| A1 build ownership | #199–#221, #224 (2026-12-14) | [BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md) |
| A2 calculation-state ownership, peak-memory gate | #211, #212, #220, #226 | [CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md) |
| RI cache test fix | #222 | `devel` run 49206403235 green on every job |
| B5 licensed-validation gate, MPI smoke in CI | #223 | [CI.md](CI.md) |
| B3 workflow routing and DH/UDH source policies | #225, #227 | [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md) |
| A3 S0–S5 | #228–#231 (2026-12-15), #233, #234 (2026-12-16) | each step's row in [DRIVER_SERVICES_SCOPE.md](DRIVER_SERVICES_SCOPE.md); `driver.cpp` 6,055 → 1,446 lines |

## Machine notes

- 8 GB host: one build or gate chain at a time; `-j4`.
- A run during host sleep can time out CTests at four threads
  (`planck-hessian-terms`, `planck-rys-box-invariance` did once); rerun alone
  before calling it a regression.
- MPI gates and `/usr/bin/time -l` need an unsandboxed shell. Run the smoke
  cases one `--case` at a time with stdin from `/dev/null`: `mpirun` otherwise
  reads a loop's remaining input and the loop ends after one case.
- The strict Python selection needs `opt_einsum`: install `python[test]` in a
  venv (`pip install -e './python[test]'`); the conda and PySCF environments
  lack it.
- A full `ctest` without `-E '^planck-regression-'` also runs the extended suite
  (~21 min) and reports the four known `rccsdt` routing failures; CI excludes it.
- Thread-identity checks compare the 17-digit `--json` output; the 8-decimal
  `Atom N:` lines hide differences at 1e-16.
- Mutation gates: apply one edit, rebuild only the target, run its test, restore
  with `git checkout`. Check the anchor string is unique first; one that matched
  inside a longer expression failed to compile and was first misread as a miss.
  Afterwards `touch` every mutated file and rebuild before the final gates: a
  restore in the same second as the mutated object leaves make thinking the
  object is current (it failed `planck-udh-stationary-transfer` on clean source).
