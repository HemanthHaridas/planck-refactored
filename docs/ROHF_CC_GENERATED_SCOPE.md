# ROHF-CCSD and ROHF-(T) on the generated kernels: scope

**Question.** What does generated UCC need so that `ucc2`…`ucc6` and
`uccsd(t)` run on an ROHF reference at a useful size, past the determinant
solver's 16 spin orbitals?

Status: scoped 2026-12-30, not started. Follows step 3 of
`docs/ROHF_CORRELATION_SCOPE.md`, where the determinant solver showed that
an exact CC on ROHF orbitals needs no new algebra.

## Short answer

Less than `vault/Status/Open Work.md` §1 assumed. The runtime already
supplies the full Fock matrix to every UCC kernel. What is missing is that
the dressed emit drops the f_ov terms, plus (T)'s f_ov term and
semicanonical denominators. No third reference type is needed.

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
  and the generated prepare calls it. Only `METHOD_SUPPORT` keeps `uccN`
  off ROHF today. That refusal is load-bearing: the current kernels would
  return a wrong energy on ROHF without any error.

## Why no third reference type

The B1 note called for a third type beside `RCCReference` and
`UCCReference`. `UCCReference` already holds every block a general-Fock
kernel reads. The real hazard is a **canonical** kernel bundle fed
f_ov ≠ 0. The guard for that is one fact recorded with the bundle (did it
emit f_ov terms?) plus one runtime check (refuse when it did not and
max|f_ov| > 1e-10). That catches it at run time without a new type.

## Steps

1. **General-Fock UCC T kernels.**
   - Let the dressed emit keep f_ov for `--ucc`: a parameter, not a second
     emit path.
   - Record it in the generated bundle; the runtime refuses canonical
     kernels when f_ov ≠ 0.
   - Decide one bundle or two from measurements:
     - extra f_ov terms per rank, 2 through 4 (6 if feasible);
     - compile time of the rank-4 UCC TU;
     - time per iteration on a UHF fixture, where f_ov = 0.

     The f_ov contractions are lower order (CCSD f_kc t_ik^ac is o³v³
     against o²v⁴), so one always-general bundle is expected to cost
     noise. Two bundles only if the measurement says otherwise.
   - Admit ROHF for `UCCGEN` in `METHOD_SUPPORT` and in
     `tests/hf_capabilities.cpp`.
2. **Semicanonical ROHF in the CC driver.** Not needed for the energy:
   CCSD is invariant to occ–occ and vir–vir rotations, and the determinant
   cases match PySCF without it. Needed for (T) (step 3), and it makes D
   exact on the diagonal. `SCF::semicanonicalize_rohf` is in
   `planck_scf_solvers` (Eigen only, policy-free); `planck_cc_blocks_*`
   (which owns the prepare) may link it, with no cycle. Do it in the
   prepare, not in `build_uhf_reference`, which is in the policy-free CC
   core and serves the determinant path unchanged.
3. **ROHF-(T).**
   - W is unchanged.
   - V gains the f_ov disconnected term: V = P(i/jk)P(a/bc) t_i^a ⟨jk||bc⟩
     + P(k/ij)P(c/ab) f_kc t_ij^ab, projected from F_N T2 with f_ov kept
     (`python/ccgen/methods/ccsd_t.py`, `build_ccsd_t_unrestricted`).
   - D from the semicanonical diagonals (step 2).
   - `src/post_hf/cc/ccsd_t.cpp` needs no term-dependent change.
4. **Λ and density (optional).** Λ is dressed and drops f_ov too (same
   line). The ROHF CC 1-RDM and dipole need step 1 applied to `--lambda`.
   The density kernels already keep f_ov.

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
