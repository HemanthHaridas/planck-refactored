# Infrastructure audit: remaining work, ordered by dependency

Handoff, 2026-12-14. Holds the merge order of the open PRs and the order of the
work left in [the audit](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md). The answer docs
hold the design, measurements and ruled-out routes; this file holds only the
order and the state of the branches. Delete it once the steps below are done or
moved into their docs. Status of record stays in `vault/Status/`.

## Where things stand

| Item | Branch / PR | State |
| --- | --- | --- |
| A1 build ownership, all libraries and the cleanup steps 1, 3, 4 | merged (#199–#221) | hosted green |
| RI cache test fix (freed-pointer comparison, glibc reuses the address) | merged ([#222](https://github.com/HemanthHaridas/planck-refactored/pull/222)) | `devel` run 49206403235 green on every job: the merged A1/A2 stack is qualified on hosted Linux |
| A2 calculation-state ownership, stages 0–4 | merged (#211, #212, #220) | hosted green with #222 |
| A2 peak-memory gate | [#226](https://github.com/HemanthHaridas/planck-refactored/pull/226) `a2/peak-memory` | docs only; unchanged (conventional 489.0 → 487.7 MB, RI 101.30 → 101.29 MB, identical energies) |
| B5 licensed-validation gate and MPI smoke cases in CI | [#223](https://github.com/HemanthHaridas/planck-refactored/pull/223) `b5/required-checks` | hosted green, including the gate and the MPI steps; ready to merge |
| A1 step 2, the consumer helper `planck_consumer` | [#224](https://github.com/HemanthHaridas/planck-refactored/pull/224) `a1/consumer-helper` | hosted green; ready to merge |
| B3 slice 1, workflow routing by behaviour | [#225](https://github.com/HemanthHaridas/planck-refactored/pull/225) `b3/workflow-seams`, stacked on #224 | locally qualified; no hosted run until retargeted |
| B3 slice 2, DH and UDH source policies | `b3/source-policies`, stacked on #225 | 12 + 6 mutations caught; local gate chain in progress; not pushed |
| A3 driver services | scope only: [DRIVER_SERVICES_SCOPE.md](DRIVER_SERVICES_SCOPE.md) | not started; S0 next |
| A2 2c (`WorkingState`), the density frame | — | deferred, triggers below |
| B1, B2, B7, B8, A4 follow-up | — | not started |

## Merge order

1. **#223 (B5).** Then protect `devel`: require Python contracts and generator
   oracles, Generated UCC compiler checks, Unlicensed C++ (OpenMP=ON) and
   (OpenMP=OFF), both licensed builds and Licensed validation; admins exempt; PRs
   need not be up to date ([CI.md](CI.md#required-checks-and-fork-pull-requests)).
   Not before #223 merges: requiring a check `devel` does not yet run would block
   every open PR.
2. **#224 (A1 step 2).**
3. **#226 (A2 peak memory).** It edits this file's former A2 section; on a
   conflict keep this version, which already records the result.
4. **#225 (B3 slice 1):** retarget to `devel` once #224 is in, push once so the
   hosted run starts, merge when green.
5. **B3 slice 2:** finish its local gates, commit (A3's scope doc goes in its own
   commit), push, open stacked on #225, then retarget and run as in 4.

Under protection a stacked PR cannot merge without a green run against `devel`,
which is the intent.

## A3: next

Order, decisions and gates are in [DRIVER_SERVICES_SCOPE.md](DRIVER_SERVICES_SCOPE.md):
eight DFT services lowest layer first, then four HF steps, each a pure move. Start
with **S0**:

- `planck-ri-cphf-matrix` links what it includes (today all of `dft_workflow`);
- the four `driver.h` exports nothing outside `driver.cpp` calls become file-local;
- the before/after log gate moves into `tests/`. It lives outside git in
  `build/a2-validation/`: `record_logs.py <bin dir> <out dir>` (the 161
  gradient/optimization/frequency cases at one and four threads, logs and
  `--json`; `ONLY=<regex>` filters by input text), `compare_logs.py`,
  `compare_json.py`; baseline logs in `logs-baseline/`. A3 extends the case list
  with the DFT TDDFT, stability, polarizability and DH cases.

S1 (the KS potential and the DH integrals out of `driver.cpp`) then breaks the
`driver.cpp` ↔ `udh_driver.cpp` cycle.

## Deferred, with a trigger each

- **A2 2c, the `WorkingState` grouping** (~300 references): with A3, once S2 and
  S3 own the fields they write, or when a third reused cache appears.
- **The frame in `DensityProvenance`:** when a caller reuses a density across a
  reorientation; none does today.
- **Immutable configuration:** ruled out until after A3
  ([CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md#ruled-out)).
- **B1** (tensor layout and spin types) with the A3 step that touches them;
  **B2** (capability representation) on A3's S6 and H2.
- **B5's leftover:** a real fork PR. GitHub does not let the owner fork their own
  repository, so it needs a second account.
- **Independent, any time:** B7 (runtime provisioning), B8 (structured results,
  from `Calculator::Results`), the A4 follow-up (public tensor fields, raw-pointer
  view lifetimes).

## Machine notes

- 8 GB host: one build or gate chain at a time; `-j4`.
- A run during host sleep can time out CTests at four threads
  (`planck-hessian-terms`, `planck-rys-box-invariance` did once); rerun alone
  before calling it a regression.
- MPI gates and `/usr/bin/time -l` need an unsandboxed shell.
- The strict Python selection needs `opt_einsum`: install `python[test]` in a
  venv (`pip install -e './python[test]'`); the conda and PySCF environments
  lack it.
- A full `ctest` without `-E '^planck-regression-'` also runs the extended suite
  (~21 min) and reports the four known `rccsdt` routing failures; CI excludes it.
- Mutation gates: apply one edit, rebuild only the target, run its test, restore
  with `git checkout`. Check the anchor string is unique first; one that matched
  inside a longer expression failed to compile and was first misread as a miss.
  Afterwards `touch` every mutated file and rebuild before the final gates: a
  restore in the same second as the mutated object leaves make thinking the
  object is current (it failed `planck-udh-stationary-transfer` on clean source).
