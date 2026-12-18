# What does each binary accept, and where is that decided?

B2 of [the infrastructure audit](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md#b2-procedural-capability-checks-scale-poorly), started 2026-12-18. Slice 1, described here, is merged (#249); the CASSCF gradient in the table below is #250.

## Short answer

A request should be refused from the input alone, by name, before any integral. It was not: refusals sat in about 20 files, many of them reached only after a converged SCF, and some requests were accepted and answered with something else. `hartree-fock` now checks workflow, reference and method against one table, `METHOD_SUPPORT` in [scf/capabilities.cpp](../src/scf/capabilities.cpp). The other rules are still separate checks.

## The inventory

Both binaries were run on 1,359 inputs (LiH, or LiH⁺ for open shells, STO-3G): every workflow × reference × method in `hartree-fock`; every workflow × reference × seven functionals in `planck-dft`; and one option at a time on top (spherical basis, RI-MP2, RI-JK, PCM, field, frozen core, polarizability, Raman, SOSCF, stability, analytic Hessian, D3). 551 ran, 635 were refused before the SCF and 173 failed after it had started.

| Finding | Runs | State |
| --- | --- | --- |
| **CASSCF and RASSCF gradients, optimizations and frequencies were Hartree-Fock ones**, with no warning. LiH CASSCF(2,2) at 1.6 Å printed 0.01726 Ha/Bohr, the RHF gradient; the CASSCF energies at ±0.001 Å give 0.0081 | 20 | refused |
| `hartree-fock` accepted `calculation tddft`, ran the SCF and reported success | 31 | refused |
| Method and reference that do not fit (RMP2 on UHF, CCSD on ROHF, ...), and coupled-cluster gradients, failed after the SCF | 159 | refused before it |
| `hessian analytic` on UHF, ROHF or MP2, and frozen-core MP2 gradients, failed after the SCF | 14 | refused before it |
| ROHF silently ignored SOSCF and `stability_check` | 14 | still ignored, with a warning |
| `planck-dft` silently ignored a post-HF method in `%begin_scf` (PBE with `correlation ccsd` gave PBE) | 4 | refused |

The MCSCF and ROHF rows leave out `tddft` runs, which the second row counts.

**After slice 1**, the same 1,359 inputs: 496 run, and the 55 newly refused are the 20, 31 and 4 above, each with a message. Nothing else changed sides, and no request fails after the SCF any more.

## The table

One row per method: the references it runs with, and whether it has no nuclear gradient, or one that optimizations and frequencies can use. CASSCF is limited to one root and exact integrals; on `devel` after #250 it has a gradient at the input geometry only, and the workflows that move atoms come with [step 2](CASSCF_GRADIENTS_SCOPE.md). A method without a row is refused, so a new one cannot fall through to the Hartree-Fock gradient, which is how CASSCF did.

One case cannot be decided from the input. `stability_follow` may promote an unstable RHF reference to UHF before the method runs, so an unrestricted method on RHF is accepted when it is set. The methods therefore keep their own reference checks.

`planck-hf-capabilities` checks all 546 combinations against expectations written out in the test, not read from the table. Nine cases in `tests/inputs/regression/capabilities/` run the findings end to end.

## Next

1. The functional-dependent rules of `dft/capabilities.cpp` as rows over functional class and workflow. `validate_workflow_support` encodes them as four nested conditions.
2. The parser's `validate_requested_methods` (`io.cpp`) moved beside the tables, so one place decides.

Numerical preconditions (grid qualification, PT2 options of the double-hybrid gradient) stay with their checks.
