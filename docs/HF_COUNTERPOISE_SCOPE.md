# What does `hartree-fock` counterpoise need to run correlated methods?

Scope, 2026-12-19. Design rules for ghosts are in [BSSE_PLAN.md](BSSE_PLAN.md); the
KS side is done ([DFT_COUNTERPOISE.md](DFT_COUNTERPOISE.md)). This document expires when
the steps land: rewrite it then as the answer to its question.

## Short answer

Very little chemistry and one refactor. MP2, frozen-core MP2 and CCSD(T) already give
PySCF's energy on a ghosted monomer. What is wrong is the HF sub-calculation: a
hand-written copy of the driver's single point that stopped at Cartesian SCF.
Replace the copy with the driver's own phases, and the spherical basis and the
post-HF methods both arrive through one mechanism.

## What was measured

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

Cartesian HF counterpoise is right: BSSE −0.0014836827 against −0.0014836810 Eh, and
interaction −0.0075424406 against −0.0075424412 Eh. The total energies differ by up to
1.5e-8 Eh; the gates should read Planck's own basis file, as the other PySCF references
do, before that is called agreement.

## Defects

1. **The method and the workflow were ignored.** The Hartree-Fock interaction energy was
   printed for MP2, CCSD, FCI, gradients and frequencies. B2 slice 2 refuses them
   ([CAPABILITIES.md](CAPABILITIES.md)).
2. **Spherical counterpoise dies with no message** (exit 255) as soon as the basis has a d
   shell: water dimer / 6-31G\* and He2 / cc-pVTZ. `run_subcalculation` stores the
   Cartesian S and T + V where a spherical SCF expects working-basis matrices. He2 /
   cc-pVDZ works because s and p shells have the same size in both. Refused by name since B2 slice 2.
3. **No regression case runs HF counterpoise.** The He2 input and its PySCF script exist
   (`he2_bsse_ccpvdz`) but are not in the manifest, which is why defect 2 went unseen.
4. **Options are dropped.** `build_subcalculator` does not copy `_mp2`, so RI-JK fails with
   a message saying `mp2_ri_basis` is missing when the input sets it.

An unconverged sub-calculation is not a defect: it is reported and stops the run.

## Steps

### 1. One single point (closes defects 2 and 4, and lifts the method refusal)

Take the phases `Driver::run` already has, in its order, as one function:
`read_basis`, `check_capabilities`, `initialize`, `build_shellpairs`,
`setup_one_electron`, `setup_scf`, `converge_scf`, then `run_post_hf`. `Driver::run`
calls it, and passes it to `run_counterpoise` as the runner, which is what `planck-dft`
does with its own `run`. Delete `run_subcalculation` and the one-argument
`run_counterpoise`; `planck_bsse_*` then no longer needs the integrals or ECP libraries.

Four things have to be decided on the way:

- **The energy returned.** MP2 and CC set `correlated_total_energy`; FCI and CASSCF set
  their own total. Return one value from one place, not a switch per method.
- **Errors.** The phases log the reason and return an exit code, and the sub-calculation
  runs under `ScopedSilence`, which silences errors too. `ScopedSilence` should let
  errors through. Its other user, the SAD guess, must be checked for errors it means to
  hide.
- **Options.** The sub-calculation copies `_mp2`, and no checkpoint path, so that no `.hfchk` or
  `.ccamp` file is shared by five runs.
- **RI stays refused by name**, as in `planck-dft`: ghosts carry no fitting functions.

It also lifts the refusal of `basis_type spherical` in `Driver::run`.

### 2. What differs between the fragments

Three inputs mean something different in the dimer and in each monomer.

| Input | Problem | Rule |
| --- | --- | --- |
| `mp2_frozen n` | the dimer freezes both monomers' cores; a monomer must freeze only its own | a `frozen a b` line in `%begin_bsse`, with a + b equal to `mp2_frozen`; refuse frozen core without it, and refuse index lists |
| reference | a fragment with multiplicity > 1 turns RHF into UHF, so RMP2 or RCCSD loses its reference | with an open-shell fragment, a correlated run needs `scf_type uhf` and the unrestricted method for all five; on a closed-shell fragment UHF from `hcore` gives RHF |
| active space | CASSCF and RASSCF need one active space per calculation, and no rule derives a monomer's from the dimer's | refuse |

FCIQMC stays refused: its error bar is larger than a typical BSSE.

### 3. The report

Print the SCF and the correlation parts of BSSE and interaction as well as the total.
They converge differently with the basis, and a reader extrapolating to the basis-set
limit needs them apart. Five energies become ten; the JSON gets the same fields.

## Gates

- **HF:** `he2_bsse_ccpvdz` enters the manifest; water dimer / 6-31G\*, Cartesian and
  spherical, all five energies against PySCF.
- **MP2:** the same dimer in both bases, all-electron and frozen core. PySCF's correlation parts
  from the table's run, to be repeated with Planck's basis file:

  | Correlation part / Eh | BSSE | Interaction |
  | --- | --- | --- |
  | MP2, Cartesian | −0.0016461555 | −0.0008233551 |
  | Frozen-core MP2, Cartesian | −0.0015179834 | −0.0008141653 |
  | MP2, spherical | −0.0013554671 | −0.0008379172 |
  | Frozen-core MP2, spherical | −0.0013090684 | −0.0008325260 |

- **CCSD(T):** one case, both fragments, against PySCF.
- **Open shell:** a radical and a closed-shell molecule with UMP2, against PySCF.
- **Unchanged:** every KS counterpoise case, and the HF log gate, since `Driver::run` is
  refactored.
- **Refusals:** frozen core without `frozen`, CASSCF, FCIQMC, RI, PCM.
- **MPI:** one case at two ranks.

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

## Order

Step 1 alone fixes a crash and gives every all-electron correlated method, so it comes
first, with the HF, MP2 and CCSD(T) gates. Step 2 follows in the same branch or the
next. Step 3 is last and touches only the report.
