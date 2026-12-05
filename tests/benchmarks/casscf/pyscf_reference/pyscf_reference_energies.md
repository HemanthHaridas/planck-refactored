# CASSCF Reference Energies

PySCF 2.12.1 reference values. Scripts: `tests/pyscf/`. Runner: `tests/pyscf/.venv/bin/python tests/pyscf/run_all.py`.
All PySCF scripts use `mol.cart = True` to match Planck `basis_type cartesian`.
Tolerance: 1e-5 Eh.

Last updated: 2026-04-08. Current status: **11/11 passing**.

See `vault/Status/Completion.md` and `vault/Status/Open Work.md` for the live
implementation status and remaining work.

---

## Single-root (SS-CASSCF) — 9/9 passing

| Input | Active space | Basis | Planck / Eh | PySCF / Eh | Delta / Eh | Status |
|---|---|---|---|---|---|---|
| h2_cas22_sto3g | CAS(2e,2o) | STO-3G | −1.1372838351 | −1.1372838345 | 6.0e-10 | **PASS** |
| lih_cas22_sto3g | CAS(2e,2o) | STO-3G | −7.8811184797 | −7.8811184639 | 1.6e-08 | **PASS** |
| water_cas44_sto3g | CAS(4e,4o) | STO-3G | −74.9760171760 | −74.9760171635 | 1.2e-08 | **PASS** |
| water_cas44_631g | CAS(4e,4o) | 6-31G | −75.9998609785 | −75.9998609866 | 8.1e-09 | **PASS** |
| water_cas44_ccpvdz | CAS(4e,4o) | cc-pVDZ | −76.0440109052 | −76.0440109036 | 1.6e-09 | **PASS** |
| water_cas44_b1 | CAS(4e,4o) | STO-3G | −74.5856163677 | −74.5856164513 | 8.4e-08 | **PASS** |
| ethylene_casscf_321g | CAS(2e,2o) | 3-21G | −77.5145223872 | −77.5145223959 | 8.7e-09 | **PASS** |
| ethylene_casscf_321g_nroot2 | CAS(2e,2o) | 3-21G | −77.5145223872 | −77.5145223959 | 8.7e-09 | **PASS** |
| ethylene_casscf_ccpvdz | CAS(2e,2o) | cc-pVDZ | −77.9524855977 | −77.9524856209 | 2.3e-08 | **PASS** |

## State-averaged (SA-CASSCF, 2 roots equal weights) — 2/2 passing

| Input | Active space | Basis | Roots | Planck SA / Eh | PySCF SA / Eh | Delta / Eh | Status |
|---|---|---|---|---|---|---|---|
| water_cas44_sto3g_sa2 | CAS(4e,4o) | STO-3G | 2 | −74.7877864783 | −74.7751378317 | 1.26e-02 | **Re-pinned 2026-10-28** — PySCF value is a saddle; see Water SA-2 note |
| ethylene_cas44_sto3g_sa2 | CAS(4e,4o) | STO-3G | 2 | −77.0034974301 | −77.0034974774 | 4.7e-08 | **PASS** |

### SAD-guess companions (P3 update, 2026-05-02)

| Input | Active space | Basis | Roots | Guess | Planck SA / Eh | PySCF SAD-start / Eh | Delta / Eh | Note |
|---|---|---|---|---|---|---|---|---|
| water_cas44_sto3g_sa2_sad | CAS(4e,4o) | STO-3G | 2 | sad (original) | −74.7877864783 | −74.7877865139 | 3.6e-08 | Matches PySCF SAD-start since 2026-10-28 (was −74.7751377977, a saddle). |
| water_cas44_sto3g_sa2_sad_uphill | CAS(4e,4o) | STO-3G | 2 | sad + `mcscf_accept_uphill` | −74.7877864784 | −74.7877865139 | 3.6e-08 | Uphill-enabled landing matches PySCF SAD-start basin. |

---

## Reference energy notes

### Water CAS(4,4) SS
PySCF references use the hcore-start converged values (both codes start from
the same RHF after the d2d branch-preservation fix, commit 46aa199).
The PySCF SAD-start minimum for water SA-2 (−74.7877865139 Eh) is now matched
within 3.6e-08 Eh by Planck when `mcscf_accept_uphill .true.` is enabled in the
SAD-guess companion input. See `vault/Status/Completion.md` for the live gate
summary and `vault/Status/Open Work.md` for remaining optimizer follow-up.

### Water SA-2
**Re-pinned 2026-10-28 (CASSCF performance scope, P3c).** −74.7751378 Eh is a
saddle point of the SA-2 energy, not a minimum: the exact CI-relaxed orbital
Hessian there has one negative eigenvalue (−0.054 to −0.065), whose mode the
gradient has no component along (|g·v| ~ 1e-16), since it breaks the
molecule's symmetry and these inputs run with symmetry off. −74.7877864783 Eh
is the minimum it falls to: its Hessian is positive definite (lowest
eigenvalue +2.5e-2). It is also PySCF's own SAD-start answer.
Before P3c, Planck's coupled orbital-CI Hessian was missing two terms, and
`numeric-newton` (a finite difference of the same Hessian) happened not to
amplify the zero component, so Planck stayed on the saddle from both starts.
With the exact Hessian a Newton step leaves it, as PySCF does without symmetry
on C1 water/cc-pVDZ (−76.0440 → −76.0781). Suppressing that escape was tried
and broke the C1, spherical and uphill cases.

Historical (pre-2026-10-28): both codes converged from `guess hcore` to −74.7751378 Eh. For `guess sad`,
Planck reaches −74.7877864784 Eh when uphill acceptance is enabled
(`mcscf_accept_uphill .true.`), matching the PySCF SAD-start basin to
3.6e-08 Eh.

### Twisted ethylene SA-2
From `guess hcore` both codes reach the same RHF (−76.8522465812 Eh) and
the SA-2 minimum −77.0034974 Eh. From a SAD start they diverge at the RHF:
Planck's SAD reaches the same RHF as its hcore start, while PySCF's `minao`
reaches a higher one (−76.7930232515 Eh, 59 mEh above) and from it the SA-2
solution −76.9930595724 Eh. So the hcore-vs-hcore comparison is the only
well-defined cross-code reference (rechecked 2026-12-04).

**Two minima (2026-12-04).** The SA-2 energy has two local minima from the
same RHF (−76.8522465812 Eh in both codes), and neither is a saddle:

- −77.0034974724 Eh, the hcore landing of PySCF and of a pure-Eigen Planck
  build. 20 random orbital kicks of 0.01–0.05 (PySCF, symmetry off) all
  reconverge to it.
- −77.0070373309 Eh, 3.5 mEh deeper, the hcore landing of a Planck build
  with `EIGEN_USE_BLAS` (Accelerate). PySCF reaches it from kicks of 0.2–0.5.

The two builds differ by 9e-7 Eh already after the first macro-iteration:
the early steps are trust-limited and their inner solves stop at a
tolerance, so last-digit differences change the step, and the BLAS run
trips the stagnation damping at iteration 4. The gate
(`ethylene_casscf_sa2_sto3g`) accepts either minimum (`metric_close_any`),
with the SA-gradient and no-plateau checks unchanged.

Which minimum each start reaches (2026-12-04, Planck, 1/2/4/8 threads):

| start | BLAS build (Accelerate) | pure-Eigen build |
|---|---|---|
| `guess hcore` | −77.0070373309 at every thread count | −77.0034974724 at every thread count |
| `guess sad` | −77.0034974724 at every thread count | −77.0034974724 at every thread count |

Both builds are thread-count invariant; the hcore start's basin depends only
on the build's arithmetic. From Planck's SAD start (same RHF) every
combination reaches the upper minimum. That is one input and one BLAS
vendor, not a proof that the SAD path is roundoff-proof; the gate keeps the
hcore start, which is the cross-code reference.

### Ethylene SS (3-21G)
Planck's hcore guess finds a deeper RHF minimum than PySCF's SAD guess
(36 mEh lower). Despite different RHF starting points, both codes converge to
the same CASSCF energy to < 1e-8 Eh, indicating the CASSCF global minimum is
the same.

---

## RHF agreement summary

| Case | PySCF RHF / Eh | Planck RHF / Eh | Delta | Notes |
|---|---|---|---|---|
| h2_cas22_sto3g | −1.1167593074 | −1.1167593103 | 2.9e-9 | |
| lih_cas22_sto3g | −7.8620238601 | −7.8620238776 | 1.8e-8 | |
| water_cas44_sto3g | −74.9629329775 | −74.9629329919 | 1.4e-8 | Bug 1 fixed |
| water_cas44_631g | −75.9839985741 | −75.9839985679 | 6.2e-9 | Bug 1 fixed |
| water_cas44_ccpvdz | −76.0271370536 | −76.0271370568 | 3.2e-9 | Bug 1 fixed |
| water_cas44_b1 | −74.9629329775 | −74.9629329919 | 1.4e-8 | |
| water_cas44_sto3g_sa2 | −74.9629329775 | −74.9629329919 | 1.4e-8 | |
| ethylene_casscf_321g | −77.3837525458 | −77.4195705536 | 3.6e-2 | Planck hcore finds deeper RHF |
| ethylene_casscf_321g_nroot2 | −77.3837525458 | −77.4195705536 | 3.6e-2 | same |
| ethylene_casscf_ccpvdz | −77.8642124227 | −77.8642124071 | 1.6e-8 | |
| ethylene_cas44_sto3g_sa2 | −76.7930232593 | −76.8522465545 | 5.9e-2 | different stationary points |
