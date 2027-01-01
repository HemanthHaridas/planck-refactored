# What does the results JSON contain, and what does it promise?

B8 of [the infrastructure audit](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md#b8-regression-automation-depends-on-presentation-text).
Slice 1, the schema's foundation, is 2026-12-28; slice 2, the omitted
results, 2026-12-29. Both binaries write the
record with `--json <path>` (`src/io/results_json.h`). `python/planck.py`
reads it, and so do the regression cases' `json_checks`.

## Short answer

Every record carries `schema_version`, `program` and `status`:
- **`"ok"`:** the calculation ran. The record names the calculation, then
  gives its results.
- **`"failed"`:** the run stopped. The record gives the exit code and the
  error, and no results.

Three rules hold for every field:
- **Not computed means absent.** A result the run did not compute is left
  out, never written as zero.
- **Non-finite means `null`.** NaN and ±Inf are written as `null`, because
  JSON has no such numbers. A `null` means "computed, not finite".
- **Full precision.** Numbers carry 17 significant digits, enough for energy
  finite differences.

Before slice 1:
- the record had no version, status or method identity;
- a failed run wrote nothing;
- a non-finite number was written as a bare `nan` or `inf`, which `json.loads`
  rejects.

## The record

**Head, on every record:**

| Field | Value |
|---|---|
| `schema_version` | `1`. It is bumped when a field is renamed or removed, or its meaning or unit changes; adding a field does not bump it |
| `program` | `"hartree-fock"` or `"planck-dft"` |
| `status` | `"ok"` or `"failed"` |

**A failed run** adds only `exit_code` and `error`. `error` is the last error
the binary logged (`Logger::last_error`), label and message, for example
`"Method : Linear response (TDDFT) needs a density functional: …"`.
`FailureRecord` writes it on any exit that did not produce results, including
input-parsing failures before the driver starts, and only on MPI rank 0.

**An `"ok"` record** then names the calculation:

| Field | Value |
|---|---|
| `calculation` | `single_point`, `gradient`, `geomopt`, `frequency`, `geomopt_frequency`, `imaginary_follow`, `linear_response`, `transition_state`, `irc`, `tsirc` |
| `reference` | `rhf`, `uhf`, `rohf` (`hartree-fock`); `rks`, `uks` (`planck-dft`) |
| `method` (`hartree-fock`) | `none`, `rmp2`, `ump2`, `rccsd`, `uccsd`, `rccsdt`, `uccsdt`, `rccgen`, `uccgen`, `casscf`, `rasscf`, `fci`, `fciqmc` |
| `functional` (`planck-dft`) | `{exchange, exchange_id, correlation, correlation_id}`: the named functional, or `custom` with its libxc ID (0 means "named") |
| `basis`, `basis_type` | the input's basis name; `cartesian` or `spherical` |
| `point_group` | the point group the calculation ran in (its last one, after a geometry optimization's symmetry SCF); `C1` when symmetry is off |
| `scf_converged` | whether the last SCF converged |
| `units` | the unit of each unsuffixed quantity: energy hartree, length bohr, gradient hartree/bohr, Hessian hartree/bohr², multipoles and polarizability atomic units, IRC arc amu^½ bohr |

These are stable machine tokens, not the log's labels. Each comes from a
switch over its enum in `results_json.h`, so a new enum value is a compiler
warning there.

**The results** follow the head, as before slice 1:
- the energies;
- `gradient`, with `gradient_max` (largest |component|) and `gradient_rms`, as
  the log defines them; the Hessian, frequencies, IR and Raman;
- the IRC path;
- multipoles; `polarizability_au`, with `polarizability_isotropic_au` (trace /
  3) and `polarizability_anisotropy_au`, from `Results`' own methods, which the
  log uses too;
- the CASSCF natural occupations, ⟨S²⟩ and root energies; the FCI root ⟨S²⟩;
- the FCIQMC estimators, the TDDFT roots and the CC dipole (slice 2, below).

Slice 1 adds `correlation_energy`, written when `has_correlation` is true;
`scf_total_energy + correlation_energy = total_energy`. CASSCF and RASSCF
publish theirs this way too (2026-12-29), as FCI does: `scf_total_energy` is
the SCF reference and `total_energy` the CASSCF energy. Before, a CASSCF run
overwrote the SCF energy, so `scf_total_energy` held the CASSCF energy and
the record had no reference energy; `water_casscf44_spherical_631gd` gates
the split. A field whose name
carries a unit (`frequencies_cm1`, `dipole_au`, …) keeps it.

Slice 2 adds, each only when computed:

| Field | Value |
|---|---|
| `fciqmc_shift`, `fciqmc_projected` | `{energy, error, plateau}`: the mean, its blocked standard error, and whether blocking reached a plateau (`false`: the error is underestimated). The shift is the reported `total_energy`; the projected energy is absent when the run suppressed it (reference too weakly occupied) |
| `excited_states` | every solved linear-response root, ascending: `{excitation_energy, oscillator_strength, transition_dipole_au}`, the energy in hartree |
| `cc_dipole_au` | the dipole of the unrelaxed CC 1-RDM (`cc_density`) |

The CASSCF natural occupations and root energies now live in
`Calculator::Results` (`cas_natural_occupations`, `cas_root_energies`), so a
geometry move clears them with the rest. `_cas_mo_coefficients` stays on
`Calculator`: it is orbital state (the checkpoint restores it as a guess, and
geometry following starts from it), not a published result.

**A counterpoise run** writes its own record (`dump_counterpoise_json`), with
the same head and identity, then its dimer, monomer, BSSE and interaction
energies.

## Who reads it

- **`python/planck.py`:**
  - parses strictly: a `NaN` or `Infinity` token is an error, not a float;
  - checks `schema_version` against the one it knows;
  - raises `RuntimeError` with the failure record's error and the log when a
    run fails.
- **`tests/run_regressions.py`:**
  - parses every `json_checks` record strictly, so each such case also checks
    the record's syntax;
  - has a check `{"field": f, "is": v}`, which compares a string, boolean or
    integer exactly. It is type-strict, because in Python `1 == True`;
  - has a check `{"field": f, "le": v}`, a numeric field at most `v` (a
    missing or `null` field fails), for convergence thresholds.
  - has checks for a field at least `v` (`ge`), below another field (`lt_field`), within
    `n_sigma` of the run's own error bar (`sigma_field`), and equal to the same field of
    another case (`case`).

## Gates

- **`planck-results-json` (unit test)** writes records with NaN and Inf
  energies and gradients, and finds `null` and no bare token. It also checks:
  - every identity field;
  - the DFT functional block and KS reference;
  - the escaping of quotes, backslashes and newlines in an error;
  - that `FailureRecord` writes a failure record with the last error when a
    run exits without results, and none on success.
- **`h2_rmp2_sto3g`** checks the HF identity, and that `scf_total_energy +
  correlation_energy` equals `total_energy`. Its existing checks compare JSON
  energies with the log's printed ones, the audit's JSON-versus-log gate.
- **`water_rks_b3lyp_d3bj_sto3g`** checks the `planck-dft` identity.
- **`water_dimer_rmp2_fc_cp_631gd`** checks the counterpoise record's head.
- **`water_spherical_tddft_hf_rejected_json`** checks a refused run's failure
  record: status, exit code and the exact error.
- **Slice 2** (`json_checks` fields take a dotted path, such as
  `fciqmc_shift.energy` or `excited_states.0.excitation_energy`):
  `water_tddft_b3lyp_casida_sto3g` (four root energies, the log's eV pins
  over Planck's hartree-to-eV constant, and two oscillator strengths),
  `h2_fciqmc_sto3g` (both estimators equal to the log, both plateaus),
  `water_rccsd_density_631g` (the CC dipole equal to the log) and
  `ethylene_casscf_sa2_sto3g` (both SA root energies and the largest
  natural occupation).

## Open (later slices)

- **Results still omitted, deliberately:** the TDDFT dominant
  contributions (log labels, not results), the CC 1-RDM and natural orbitals
  themselves (in the checkpoint, for `chkdump --natural`), the FCIQMC
  coefficient ratios (a diagnostic).
- **Migrating `checks` to `json_checks`:** case by case, wherever a field
  exists. Log assertions stay where they test presentation or diagnostics.
  - **Energies, done 2026-12-29:** 381 energy pins in 342 cases moved to the
    record (log `checks` 1,387 → 1,006, `json_checks` 147 → 528).
    `rhf_total_energy` became `scf_total_energy` or `total_energy`, whichever
    holds the reference in that case's record (the log's last "Total Energy"
    line is the SCF energy after MP2 or CC, the CASSCF energy after CASSCF);
    `dft_total_energy` became `total_energy` (for a double hybrid the log line
    includes PT2; otherwise the two are equal); `mp2`, `rccsd`, `rccsdt`,
    `fci`, `casscf` and `correlated_total_energy`, and `geomopt_final_energy`,
    became `total_energy`; `dispersion_energy` stayed `dispersion_energy`. Each
    pin takes its value as the runner resolves it, from
    `tests/pyscf/regression_references.json` where that overrides the
    manifest. Every pin was run beside its log check before the log check
    was deleted; all held but one.
  - **The exception, `water_casscf44_spherical_631gd`**, stays on the log: a
    CASSCF run overwrites `Results::total_energy` with the CASSCF energy, so
    the record has no SCF reference energy. Fixed separately, by CASSCF
    publishing its energy as the correlated total, as FCI does.
  - **How each step runs.** For each log metric, pick the field that holds
    its reference (resolved as the runner resolves it). Add the pin beside
    the log check and run every affected case. Delete the log check only
    where the pin held; a case whose pin fails stays on the log and is
    explained. Edit the manifest text-surgically, so its hand formatting
    stays.
  - **Fields that existed, done 2026-12-30:** 533 checks in 139 cases (log
    `checks` 1,006 → 473, `json_checks` 528 → 1,061), each run beside its
    log check first; all held. Merging `devel` brought ten ROHF and other
    Raman cases and three ROHF polarizability cases, moved the same way (their
    six SCF energies to `total_energy`).
    - gradients: 62 `gradient_close` checks → a `matrix` check on
      `gradient`. The record's gradient is the log's printed one, in the same
      frame, symmetry-on cases included;
    - frequencies, IR and Raman: 373 checks (`vib_freq_N`, `ir_intensity_N`,
      `raman_activity_N`, `depolarization_N`, `raman_cross_section_N`) →
      element N−1 of `frequencies_cm1`, `ir_intensities_km_mol`,
      `raman_activities_A4_amu`, `depolarization_ratios`,
      `raman_cross_sections_1e-30_cm2_sr`;
    - counterpoise: 98 `cp_*` checks → `dimer_energy`, `monomer_{a,b}_energy`,
      `monomer_{a,b}_cp_energy` (the log's ghosted E(A)\*, E(B)\*), `bsse`,
      `interaction_cp`, and their `_scf` / `_correlation` parts.
  - **`point_group`, done 2026-12-30:** it joins the head, beside
    `basis_type` (it names the calculation), and the 31 `metric_eq` log
    checks became `{"field": "point_group", "is": …}`, each run beside its
    log check first; all held. A field added, so `schema_version` stays 1.
  - **Derived fields, done 2026-12-30:** `gradient_max`, `gradient_rms`,
    `polarizability_isotropic_au` and `polarizability_anisotropy_au` join the
    record, and 126 log checks in 72 cases move to them (log checks 466 →
    340): 64 polarizability, 16 gradient max/rms (close and `le`), 32
    `geomopt_final_gradient_max` thresholds (→ `gradient_max` `le`), and 14
    presence checks another pin of the case covers. Each ran beside its log
    check first. On all 31 optimizations and saddle searches that carry the
    threshold, the record's `gradient_max` equals the log's "Final max|g|" to its printed digits, so
    the record's gradient is the optimizer's last one. 18 duplicate pins left
    by the earlier steps were removed (`json_checks` 1,155 → 1,248).
    - **Found on the way:** a planck-dft saddle search's record had no
      gradient. The analytic KS Hessian of its frequency check reran the
      reference SCF through `move_to_geometry`, which clears the published
      results. It now works on the reference in place, as the HF one does
      (`docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md`), and
      `vinyl_alcohol_13shift_b3lyp_tsopt_321g`'s threshold moved too (log
      checks 339).
    - **Kept on the log:** `water_radical_cation_ump2_gradient_smoke`'s two
      presence checks, which nothing else in the case covers.
  - **TDDFT roots, done 2026-12-30:** 69 `lr_rootN_energy_ev` checks in 20
    cases → `excited_states.N-1.excitation_energy`, the value and its atol
    divided by Planck's `HARTREE_TO_EV` (27.211386245988), as slice 2's gate
    did; that gate's case already pinned its roots, so its log checks only
    went. Each ran beside its log check first; all held (log checks 339 →
    270, `json_checks` 1,263 → 1,328).
  - **The rest that had a field, done 2027-01-01:** 122 checks in 74 cases (log checks
    297 → 175): the remaining correlated totals, the in-case orderings (a correlated
    energy below its SCF energy), the CC dipole, the IRC energies, the saddle's
    imaginary frequency (`frequencies_cm1.0`, negative), six gradients, the FCIQMC
    error-bar checks and the cross-case comparisons. Same references and tolerances;
    a cross-case tolerance of 0 now compares 17 digits, not the log's 10. New forms:
    `ge`, `lt_field`, `sigma_field` with `n_sigma`, and `case`.
  - **What remains** (175 log checks):
    1. **Needs a field first:** the CC density norms and traces, natural occupations and
       Λ norms (66).
    2. **Stay on the log:** the stability eigenvalues (decided 2026-12-29), SCF and SOSCF
       iteration counts and last gradients, the CASSCF SA gradient norms and other
       convergence diagnostics, and every `contains` / `not_contains` text check. They
       test the log, as the audit intends.
- **Checkpoint format evolution** stays separate, as the audit says.
