# What does `hartree-fock` counterpoise need to run correlated methods?

Scope, 2026-12-19. Step 1 passed its full gate on 2026-12-21
([below](#1-one-single-point-implemented)) and is merged (#254). Steps 2 and 3 are on
`bsse/frozen-and-report` and passed their full gate on 2026-12-22 ([below](#gates-for-steps-2-and-3)). Design rules
for ghosts are in [GHOST_ATOMS.md](GHOST_ATOMS.md); the KS side is done ([DFT_COUNTERPOISE.md](DFT_COUNTERPOISE.md)). This document expires when
the steps land: rewrite it then as the answer to its question.

## Short answer

Very little chemistry and one refactor. The HF sub-calculation was a hand-written copy of
the driver's single point that stopped at Cartesian SCF. It is gone: each fragment now runs
the driver's own reference and post-HF method, so the spherical basis, all-electron MP2,
coupled cluster and FCI came through one mechanism. What is left is input that means
something different in each fragment (step 2) and the report (step 3).

## What was measured before the work

Water dimer, 6-31G\*, second monomer ghosted, one thread; PySCF 2.15.0 with its own
6-31G\*.

| Correlation energy of the ghosted monomer / Eh | Planck | PySCF |
| --- | --- | --- |
| MP2, Cartesian | −0.1890804479 | −0.1890804509 |
| MP2, spherical | −0.1866395612 | −0.1866395646 |
| Frozen-core MP2, Cartesian | −0.1866232134 | −0.1866232169 |
| Frozen-core MP2, spherical | −0.1850044071 | −0.1850044103 |
| CCSD, Cartesian | −0.1978653314 | −0.1978653329 |
| (T), Cartesian | −0.0019387133 | −0.0019387133 |
| CCSD, spherical | −0.1956519982 | −0.1956520040 |
| (T), spherical | −0.0018015829 | −0.0018015827 |

The small differences are PySCF's own basis and Bohr constant. With Planck's, the gates below
agree to 2e-9 Eh or better.

## Defects found

1. **The method and the workflow were ignored.** The Hartree-Fock interaction energy was
   printed for MP2, CCSD, FCI, gradients and frequencies. B2 slice 2 refused them
   ([CAPABILITIES.md](CAPABILITIES.md)); step 1 runs the methods.
2. **Spherical counterpoise died with no message** (exit 255) as soon as the basis has a d
   shell: water dimer / 6-31G\* and He2 / cc-pVTZ. `run_subcalculation` stored the
   Cartesian S and T + V where a spherical SCF expects working-basis matrices. He2 /
   cc-pVDZ worked because s and p shells have the same size in both. Fixed by step 1.
3. **No regression case ran HF counterpoise.** The He2 input and its PySCF script existed
   (`he2_bsse_ccpvdz`) but were not in the manifest, which is why defect 2 went unseen.
4. **Options were dropped.** `build_subcalculator` did not copy `_mp2`. RI-JK failed with a
   message saying `mp2_ri_basis` was missing when the input set it, and double-hybrid
   counterpoise in `planck-dft` ignored `mp2_frozen` and `mp2_use_ri`.

An unconverged sub-calculation is not a defect: it is reported and stops the run.

## Steps

### 1. One single point (implemented)

`converge_reference` (`src/hf_driver.cpp`) holds the phases from the basis to the converged
SCF. `Driver::run` calls it, and so does `fragment_energy`, which adds `run_post_hf` and
returns `Calculator::current_total_energy()`. `run_counterpoise` takes that as its runner, as
it takes `planck-dft`'s. Counterpoise calls no engine any more, so it is one policy-free library,
`planck_bsse`, instead of one per policy.

- **Errors are no longer silenced.** The phases log why they failed and return an exit code, and
  fragments run under `ScopedSilence`. It now mutes everything but errors.
- **Refused by name** in both binaries (`validate_request_support`): CASSCF, RASSCF, FCIQMC,
  RI, frozen core, FCIDUMP, and a correlated method on an RHF reference with an open-shell
  fragment, which would turn into UHF.

Gates, all against PySCF with Planck's basis files (`tests/pyscf/cp_hf_references.py`): the five
energies, BSSE and interaction of each case, to 2e-9 Eh (1e-8 for CCSD(T)).

| Case | What it covers |
| --- | --- |
| `he2_bsse_ccpvdz` | the original HF case |
| `water_dimer_rhf_cp_631gd`, `..._spherical_631gd` | HF, and the spherical d shells that crashed |
| `water_dimer_rmp2_cp_631gd`, `..._spherical_631gd` | MP2 in both bases |
| `water_dimer_ccsdt_cp_spherical_631gd` | CCSD(T) |
| `oh_water_ump2_cp_631gd` | UMP2 with a radical fragment |
| `h2_dimer_fci_cp_631g` | FCI, whose total is not SCF plus a correction |
| `water_dimer_rmp2_cp_mpi_smoke` | two ranks against serial |

State of the full gate (2026-12-19, on #253's branch): the build and its ownership tests, both
capability tests, the refusal and counterpoise cases, strict Python, CTest, 346 of 346 core
cases at four threads and at one, and 27 of 27 MPI smoke cases pass. The HF log comparison
(2026-12-21, `HF=1 tests/log_gate.py`, 606 runs, the parent commit `e3c1d6be` against this
branch) differs only where intended: three counterpoise refusals now name their reason, and the
six new counterpoise cases are refused on the parent and run here. `dihydrogen_rmp2_ccpvdz`
differs at roundoff, as it does between two runs of one binary. A first comparison also flagged
eleven coupled-cluster cases. Its baseline had been configured without three of `build/`'s
`PLANCK_CC_*` options, which changes the RCCSDT routing. Against a baseline with the same
options, all 31 CC cases (62 runs, every results JSON) are identical apart from the new
counterpoise CCSD(T) case.

### 2. What differs between the fragments (implemented)

Three inputs mean something different in the dimer and in each monomer.

| Input | Problem | Rule |
| --- | --- | --- |
| `mp2_frozen n` | the dimer freezes both monomers' cores; a monomer must freeze only its own | a `frozen a b` line in `%begin_bsse`, with a + b equal to `mp2_frozen`; refuse frozen core without it, and refuse index lists |
| reference | a fragment with multiplicity > 1 turns RHF into UHF, so RMP2 or RCCSD loses its reference | done in step 1: such a run needs `scf_type uhf` and the unrestricted method for all five; on a closed-shell fragment UHF from `hcore` gives RHF |
| active space | CASSCF and RASSCF need one active space per calculation, and no rule derives a monomer's from the dimer's | refuse |

FCIQMC stays refused: its error bar is larger than a typical BSSE.

As built: `OptionsBSSE::_frozen` holds the counts; `build_subcalculator` gives the dimer
a + b and each monomer, ghosted or not, its own (the ghosts bring functions but no electrons,
so a ghosted monomer's lowest occupied orbitals are still its own core). The rule is in
`validate_request_support`, so it holds in both binaries, double hybrids included.

### 3. The report (implemented)

Print the SCF and the correlation parts of BSSE and interaction as well as the total.
They converge differently with the basis, and a reader extrapolating to the basis-set
limit needs them apart. Five energies become ten; the JSON gets the same fields.

As built: `run_spec` returns each sub-calculation's total and, when it added a correlation
energy (`have_correlated_total_energy`), its SCF or KS energy. A "Counterpoise Parts" block
follows the report only then, and the existing report lines are unchanged. Counterpoise wrote
no results JSON before; `dump_counterpoise_json` now writes the energies, each with an `_scf`
part, and the correlation part of BSSE and both interactions.

## Gates for steps 2 and 3

- Frozen-core MP2 on the water dimer in both bases. PySCF's correlation parts, with its own
  6-31G\*, before the work:

  | Correlation part / Eh | BSSE | Interaction |
  | --- | --- | --- |
  | Cartesian | −0.0015179834 | −0.0008141653 |
  | Spherical | −0.0013090684 | −0.0008325260 |

  With Planck's basis file (`tests/pyscf/cp_hf_references.py`) they are −0.0015179844 and
  −0.0008141650 (Cartesian), −0.0013090694 and −0.0008325258 (spherical), and Planck equals
  them to 3e-10 Eh: `water_dimer_rmp2_fc_cp{,_spherical}_631gd`, which also check the five
  energies, the SCF parts and the JSON.
- Frozen core without a `frozen` line, or with counts that do not add up, is refused:
  `h2_dimer_frozen{,_mismatch}_counterpoise_rejected` and seven `planck-hf-capabilities` probes.
- The same for a double hybrid in `planck-dft`: `water_dimer_rks_b2plyp_fc_cp_631gd`, B2PLYP with
  frozen core against PySCF's KS energy plus 0.27 × frozen-core MP2 on the same ghost grids
  (`tests/pyscf/cp_dft_references.py`), to 1e-9 Eh.
- All 18 counterpoise cases pass, including every step-1 case unchanged.
- The full gate (2026-12-22, `9ca760be`): the build and ownership test, both capability tests
  (546 and 3,696 combinations), strict Python, the 62 refusal and counterpoise cases, CTest,
  349 of 349 core cases at four threads and at one, and 27 of 27 MPI smoke cases pass. The HF log
  comparison against #254 (`f24f1450`, built with `build/`'s `PLANCK_CC_*` options) differs only
  where intended: the correlated counterpoise cases (MP2, UMP2, CCSD(T), FCI) gain the
  "Counterpoise Parts" block with no other line changed, every counterpoise case now writes its
  results JSON, the frozen-core refusal names the `frozen` line, the mismatch input (a parse
  error on #254) gets its own refusal, and the two frozen-core cases are new.
  `dihydrogen_rmp2_ccpvdz` differs at roundoff, as between two runs of one binary.

## Cost

Five calculations, three of them in the full dimer basis. They run one after another and
the ghosted monomers have fewer occupied orbitals than the dimer, so the dimer alone
sets the peak memory.

A monomer with no virtual orbitals (He / STO-3G) stops in MP2 with a message. Keep
that: a minimal basis has no correlation to correct.

## Not in this scope

- **Counterpoise gradients and optimization.** The gradient is the same linear combination of five
  gradients, but the ghost-centre derivative terms have no gate in `hartree-fock`.
- N-body counterpoise, and counterpoise under PCM (a cavity around ghosts is undefined).
