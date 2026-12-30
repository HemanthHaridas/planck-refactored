# ROHF-CCSD and ROHF-(T) on the generated kernels: scope

**Question.** What does generated UCC need so that `ucc2`…`ucc6` and
`uccsd(t)` run on an ROHF reference at a useful size, past the determinant
solver's 16 spin orbitals?

Status: done 2026-12-30 (steps 1–4). Follows step 3 of
`docs/ROHF_CORRELATION_SCOPE.md`, where the determinant solver showed that
an exact CC on ROHF orbitals needs no new algebra.

## Short answer

Less than `vault/Status/Open Work.md` §1 assumed. The runtime already
supplies the full Fock matrix to every UCC kernel. What was missing was
that the dressed emit dropped the f_ov terms (fixed, step 1); what remains is
(T)'s f_ov term and semicanonical denominators. No third reference type is
needed.

## What is already there (read and measured 2026-12-30)

- **The runtime supplies f_ov.** `prepare_generated_ucc_state`
  (`src/post_hf/cc/generated_arbitrary_prepare.cpp`) forms Cᵀ F_σ C per
  spin from the persisted SCF Fock matrices. `build_ucc_fock_blocks`
  (`ucc_blocks.cpp`) stores its `oo`, `ov` and `vv` blocks. `f_oo` and
  `f_vv` keep their off-diagonal elements.
- **The update is general.** `update_amplitudes_with_jacobi_diis` does
  t += R / D on the full residual, so ε only sets the preconditioner, as in
  the determinant solver.
- **The algebra is general.** `generate_cc_equations` defaults to
  `canonical_fock=False`. The undressed and density emits already keep
  f_ov.
- **Only the dressed emit drops f_ov.** `print_cpp_planck` forces
  `canonical_fock=not density` (`python/ccgen/generate.py`, the
  `dress_operators` branch), so the T and Λ kernels lose every f_ov term.
  Production UCC is dressed (`--ucc --dressing derived`).
- **Probe:** UCC CCSD emitted through the production route with that line
  forced to `False` (`print_cpp_planck("ccsd", dressing="derived", ucc=True,
  force_arbitrary=True)`):

  | | f_ov terms kept |
  |---|---|
  | energy | 1 of 3 |
  | singles | 3 of 14 |
  | doubles | 4 of 68 |
  | emitted lines | 6,024 → 6,330 |
  | emit time | 0.6 s |
  | new blocks read | `spin_block("ov","aa")`, `("ov","bb")`, which `build_ucc_fock_blocks` already provides |

  Not compiled or run yet.
- **The reference already reaches the kernels.** Since step 3,
  `build_uhf_reference` accepts ROHF (common orbitals, ε_σ = diag(Cᵀ F_σ C)),
  and the generated prepare calls it. Before step 1, only `METHOD_SUPPORT`
  kept `uccN` off ROHF, and that refusal was load-bearing: the canonical
  kernels would have returned a wrong energy on ROHF without any error.

## Why no third reference type

The B1 note called for a third type beside `RCCReference` and
`UCCReference`. `UCCReference` already holds every block a general-Fock
kernel reads. The real hazard is a **canonical** kernel bundle fed
f_ov ≠ 0. The guard for that is one fact recorded with the bundle (did it
emit f_ov terms?) plus one runtime check (refuse when it did not and
max|f_ov| > 1e-10). That catches it at run time without a new type.

## Steps

1. **General-Fock UCC kernels: done (2026-12-30).**
   - `print_cpp_planck` keeps f_ov for derived UCC (`general_fock = density
     or (ucc and dressing == "derived")`), so the UCC T and Λ kernels now
     carry the f_ov terms. RCC and the reproduction-only `recognized` route
     still drop them.
   - One bundle. On UHF the f_ov terms multiply zeros, and they are cheap:

     | | CCSD | CCSDT | CCSDTQ |
     |---|---|---|---|
     | f_ov terms | 8 / 85 | 24 / 510 | 81 / 3,253 |
     | share of summed per-term cost (best tree, o = 10, v = 50) | 0.36 % | 0.44 % | 0.52 % |
     | largest f_ov step | o³v² | o⁴v³ | o⁵v⁴ |

     Emitted UCC lines grow 5 % (CCSD), 3.7 % (CCSDT) and 3.8 % (Λ-CCSD),
     at unchanged emit time. The kernels read only `spin_block("ov", "aa" |
     "bb")`, which `build_ucc_fock_blocks` already builds. The incremental
     rebuild that regenerates every CC kernel took 13.5 min at `-j4`.
   - No runtime guard: every UCC bundle a build emits is now general-Fock,
     and no canonical UCC kernel can be linked. Add the guard if one is
     ever emitted again.
   - `METHOD_SUPPORT` admits ROHF for `UCCGEN` (`uccsd_gen`, `uccN`).
     ROHF with (T) was refused by name until step 3 lifted it.
   - Gates (`tests/pyscf/rohf_ucc_generated_references.py`), all to every
     printed digit:
     - `cc.UCCSD(rohf)`: OH Cartesian 6-31G*, water⁺ spherical 6-31G*,
       C1 CH3 Cartesian 6-31G*.
     - OH / STO-3G equal to the determinant-space case.
     - `ucc3` on doublet Li and `ucc4` on triplet Be, 6-31G: CC at full
       excitation rank is FCI, so equal to PySCF FCI.
     - Λ and the unrelaxed 1-RDM (OH / 6-31G) against PySCF `solve_lambda`
       and `make_rdm1` on ROHF: block rms (D_ov to 3e-12), traces, natural
       occupations and the dipole. Step 4 needed nothing more.
     - Every UHF UCC, Λ, density and UCCSD(T) case, MPI included, unchanged
       (13 cases).
2. **Semicanonical ROHF in the CC driver: done (2026-12-30).**
   `generated_ucc_reference` in `src/post_hf/cc/uccgen.cpp` (the UCC driver,
   compiled with the executables) semicanonicalizes an ROHF reference with
   `SCF::semicanonicalize_rohf` and hands it to
   `prepare_generated_ucc_state`, which now takes the reference instead of
   building one. Not in `build_uhf_reference`: `planck_cc_core` calls
   nothing outside CC. Every user of the CC orbitals (integrals, Fock
   blocks, restart, the density's AO transform, the `.ccamp` checkpoint)
   reads them from that one reference; three of them had read the SCF's
   coefficients directly. The CCSD energies, Λ and density pins of step 1
   are unchanged on the rotated orbitals, as invariance requires.
3. **ROHF-(T): done (2026-12-30).**
   - W is unchanged.
   - V gains the nine disconnected f_ov terms, V = P(i/jk)P(a/bc)
     [t_i^a ⟨jk||bc⟩ + f_ia t_jk^bc], projected from F_N T2
     (`build_ccsd_t_equations(general_fock=True)`, used by
     `build_ccsd_t_unrestricted`; restricted V unchanged at 6 terms). The
     UCC V block kernel binds the Fock blocks (`_fock_view_bindings`).
   - D from the semicanonical diagonals (step 2). `ccsd_t.cpp` unchanged.
   - The ROHF (T) refusal is gone.
   - Equal to PySCF UCCSD + `ccsd_t` on the semicanonical orbitals to
     every printed digit: E(T) −0.0013522907 (OH, Cartesian 6-31G*),
     −0.0013856576 (water⁺, spherical 6-31G*), −0.0021699058 (C1 CH3).
     Psi4 1.11 `ccenergy` ROHF-CCSD(T) on OH: E(T) −0.0013522908, E_corr
     1.7e-9 off (its own basis library and Bohr constant).
4. **Λ and density: done with step 1.** The same line governs `--lambda`;
   the density kernels already kept f_ov.

## Gates

- **Energies:** PySCF 2.15 `cc.UCCSD(rohf_mf)`, every printed digit:
  - OH and C1 water⁺ / 6-31G*, Cartesian and spherical;
  - C1 CH3 / 6-31G*.
- **Same answer as the determinant solver:** `ucc2` equals
  `{oh,nh2}_rohf_uccsd_sto3g` to every printed digit (exact against exact,
  no outside reference needed).
- **Higher ranks:** `ucc3` and `ucc4` on OH / STO-3G against the
  determinant solver at rank 3 (`solve_determinant_cc`, ranks ≤ 3) and
  against PySCF where it has the method.
- **(T):** PySCF `UCCSD(T)` on the **semicanonical** orbitals (pass them as
  `mo_coeff`). PySCF's `uccsd_t` already contracts `fvo` and takes D from
  the Fock diagonal, so on unrotated ROHF orbitals it is a different,
  orbital-dependent number. Independent check: Psi4 1.11 `ccenergy`
  ROHF-CCSD(T) (`~/miniforge3/envs/psi4`, semicanonical by default).
- **Nothing else moves:** every UHF UCC and UCCSD(T) case unchanged to
  every printed digit (they have f_ov = 0); the generated-file diff limited
  to the f_ov terms.

## Not in scope

ROHF-CC gradients. RCC (closed shell, f_ov = 0 by construction). The
hand-written tensor UCCSD/UCCSDT, which step 1 makes unnecessary for ROHF.
