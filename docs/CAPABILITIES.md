# What does each binary accept, and where is that decided?

B2 of [the infrastructure audit](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md#b2-procedural-capability-checks-scale-poorly), started 2026-12-18. Slice 1, the methods, is merged (#249); the CASSCF gradient in its table is #250. Slice 2, the functionals and the rules the parser held, is #253. Slice 3, the last of `hartree-fock`'s separate checks, is 2026-12-28 (below).

## Short answer

A request should be refused from the input alone, by name, before any integral. It was not: refusals sat in about 20 files, many of them reached only after a converged SCF, and some requests were accepted and answered with something else. Three checks now decide, in this order:

| Check | Decides | Called by |
| --- | --- | --- |
| `SCF::validate_request_support` ([scf/capabilities.cpp](../src/scf/capabilities.cpp)) | requests that exclude each other whatever the method: field, polarizability, Raman, PCM, counterpoise | both binaries, first, before counterpoise splits the molecule |
| `SCF::validate_method_support`, table `METHOD_SUPPORT` (same file) | workflow, reference and method, and the method's derivatives under RI-MP2 and RI-JK | `hartree-fock` |
| `DFT::Driver::validate_functional_support`, table `FUNCTIONAL_SUPPORT` ([dft/capabilities.cpp](../src/dft/capabilities.cpp)) | workflow, options and functional | `planck-dft`, and again if a stability follow turns RKS into UKS |

`hartree-fock` has no other method-level check. The parser checks only that values are in range.

## The inventory (slice 1)

Both binaries were run on 1,359 inputs (LiH, or LiH⁺ for open shells, STO-3G): every workflow × reference × method in `hartree-fock`; every workflow × reference × seven functionals in `planck-dft`; and one option at a time on top (spherical basis, RI-MP2, RI-JK, PCM, field, frozen core, polarizability, Raman, SOSCF, stability, analytic Hessian, D3). 551 ran, 635 were refused before the SCF and 173 failed after it had started.

| Finding | Runs | State |
| --- | --- | --- |
| **CASSCF and RASSCF gradients, optimizations and frequencies were Hartree-Fock ones**, with no warning. LiH CASSCF(2,2) at 1.6 Å printed 0.01726 Ha/Bohr, the RHF gradient; the CASSCF energies at ±0.001 Å give 0.0081 | 20 | refused |
| `hartree-fock` accepted `calculation tddft`, ran the SCF and reported success | 31 | refused |
| Method and reference that do not fit (RMP2 on UHF, CCSD on ROHF, ...), and coupled-cluster gradients, failed after the SCF | 159 | refused before it |
| `hessian analytic` on UHF, ROHF or MP2, and frozen-core MP2 gradients, failed after the SCF | 14 | refused before it |
| ROHF silently ignored SOSCF and `stability_check` | 14 | SOSCF still ignored, with a warning; stability runs since #275 |
| `planck-dft` silently ignored a post-HF method in `%begin_scf` (PBE with `correlation ccsd` gave PBE) | 4 | refused |

The MCSCF and ROHF rows leave out `tddft` runs, which the second row counts.

**After slice 1**, the same 1,359 inputs: 496 run, and the 55 newly refused are the 20, 31 and 4 above, each with a message. Nothing else changed sides, and no request fails after the SCF any more.

## The method table

One row per method: the references it runs with, and whether it has no nuclear gradient, or one that optimizations and frequencies can use. CASSCF derivatives are limited to one root and exact integrals, and the workflows that move atoms refuse `target_irrep` and the irrep counts ([why](CASSCF_GRADIENTS_SCOPE.md)). A method without a row is refused, so a new one cannot fall through to the Hartree-Fock gradient, which is how CASSCF did.

One case cannot be decided from the input. `stability_follow` may promote an unstable RHF reference to UHF before the method runs, so an unrestricted method on RHF is accepted when it is set. The methods therefore keep their own reference checks.

`planck-hf-capabilities` checks all 546 combinations against expectations written out in the test, not read from the table. Nine cases in `tests/inputs/regression/capabilities/` run the findings end to end.

## Slice 3: the spherical, RI-MP2 and RI-JK checks

`hartree-fock` ran three more checks before the method table, each one function. After slice 3 it runs only the table:

- **Spherical basis:** deleted. Every method and every workflow `hartree-fock` runs is supported in a spherical basis. The gate's method `switch` refused nothing, and of the workflows it refused only TDDFT, which the method table refuses for every basis. Its boundary case, `water_spherical_tddft_hf_rejected`, now reads the method table's message.
- **RI-MP2 (`mp2_use_ri`):** a column, the references with which a method's derivatives run under RI. RMP2 on RHF, UMP2 on UHF; no RI-ROMP2 and no RI-CASSCF gradient. The RI-CASSCF refusal, a special case beside the table, became the CASSCF row's empty entry. The column follows the table's `stability_follow` rule: an RHF reference that may become UHF keeps UMP2's RI derivatives, as the old check allowed.
- **RI-JK (`scf_ri_jk`):** a column, whether a method's derivatives run under RI-JK, which is Hartree-Fock only. The two rules that do not depend on the method, no RI-JK gradient with PCM and RI-JK needing an auxiliary basis, sit beside the table as preconditions. They stay out of `validate_request_support`, which `planck-dft` also calls.

**Nothing changed sides.** A temporary oracle compiled the three old checks and the old method table verbatim and compared them with the new `validate_method_support` over every combination of the inputs they read: workflow (10), reference (3), method (13), spherical, `mp2_use_ri`, `scf_ri_jk`, auxiliary basis, PCM, `nroots` 1 or 2, `stability_follow` and `target_irrep`. That is 99,840 requests. Both accept 11,488 and refuse 88,352, and every refusal has a message. The first version of the RI-MP2 column missed the `stability_follow` rule; the oracle found it as 256 mismatches, all UMP2 on RHF with `stability_follow`.

**Found, kept.** The old RI-MP2 check refused every derivative with `mp2_use_ri` on ROHF, whatever the method, so an ROHF Hartree-Fock gradient with that flag set is refused although no MP2 runs (`water_cation_rohf_ri_mp2_gradient_rejected`). The table keeps the rule, because slice 3 must not enable a combination. Relaxing it is a separate change, which needs a check of what `mp2_use_ri` does to a Hartree-Fock gradient.

## The functional table

One row per functional feature that restricts something: VV10, global double hybrid, range-separated double hybrid. The columns are what can be asked for: gradients (with optimization and frequencies), TDDFT, the orbital Hessian (SOSCF and stability), polarizability, gradients in a spherical basis or with PCM, and RI-JK. A functional can match several rows (ωB97M-V is a range-separated VV10 meta-GGA), and a request runs when every matching row allows it. A feature without restrictions, such as range separation alone, has no row.

This replaced five checks, one of them with four nested conditions. The refusal messages are generated from the row and the column. Numerical preconditions stay beside the table as checks on the gradients it admits: the qualified grids of meta-GGA and UKS double-hybrid gradients, and the PT2 options of double-hybrid gradients.

`planck-dft-capabilities` checks 3,696 combinations of eight real libxc functionals, reference, workflow, option and grid against expectations written out in the test.

## What slice 2 found

The first inventory added one option at a time, so it missed pairs. Running the pairs on two H2 molecules found:

| Finding | State |
| --- | --- |
| **`hartree-fock` counterpoise ignored the method and the workflow.** MP2, CCSD and FCI, and gradients, optimizations, frequencies and TDDFT, all printed the Hartree-Fock interaction energy and exited 0. Counterpoise returns before the method table was read | refused; also polarizability and stability analysis, which both binaries ignored |
| `planck-dft` ran TDDFT on a PCM reference with a response kernel that has no solvent term | refused |
| `METHOD_SUPPORT` accepted ROHF-MP2 gradients; only a second rule in the parser stopped them | refused by the table's check; the parser's copies are gone |
| Stability analysis with PCM, in both binaries, used an orbital Hessian without the solvent term | refused until the term exists |
| Spherical `hartree-fock` counterpoise exited 255 with no message when the basis has a d shell | refused, then fixed by [step 1 of its scope](HF_COUNTERPOISE_SCOPE.md), which also runs all-electron MP2, coupled cluster and FCI |

**Post-HF counterpoise energies printed by earlier versions are Hartree-Fock ones.** Double-hybrid counterpoise in `planck-dft` was not affected: its sub-calculations include the PT2 part.

Nothing else changed sides. The old and new rules were compared on random requests combining many options at once: 3 million for `hartree-fock`, where the only differences are the counterpoise refusals above (the PCM stability refusal came after it), and 6.4 million over the eight functionals for `planck-dft`, where `validate_functional_support` agrees with the five checks it replaced on every one.

## Open

- **The PCM term of the orbital Hessian.** Stability analysis, SOSCF (which falls back to DIIS under PCM), polarizability and TDDFT all need it. It enters the singlet channels only: a triplet rotation does not change the total density.
- Whether `mp2_use_ri` should refuse a Hartree-Fock ROHF gradient (slice 3, "Found, kept").
