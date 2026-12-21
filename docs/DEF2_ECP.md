# How does Planck run def2 basis sets, including the ECPs for heavy elements?

Answered 2026-11-07 (opened as a scope 2026-10-26). Status lives in
`vault/Status/`. Landed in PR #180; libecpint is pinned to upstream v1.1.0.

## Answer

**def2 runs for H–Rn in both binaries: HF, post-HF and DFT single points,
gradients, geometry optimizations, frequencies, TDDFT and stability analysis,
matching PySCF to ≤1e-9 Eh and ≤3e-8 Ha/Bohr.** H–Kr needed only basis files.
From Rb onward the core electrons are replaced by the def2 effective core
potentials (ECPs), computed by libecpint, pinned to upstream v1.1.0
(`d7966f19`), which carries PR #81 (see Findings). The ECP reaches every method through two things only: H_core
(`_compute_potential` = V_ne + U) and the electron count (Z − n_core via
`total_nuclear_charge()`), plus one gradient term.

| works | refused, with a message |
|---|---|
| def2-SVP, -SVPD, -TZVP, -TZVPP, -QZVP for H–Rn, spherical | A checkpoint load or cross-basis projection between different ECP cores (falls back to the core guess) |
| RHF/UHF/ROHF energies, gradients, geometry optimization, frequencies | Basis or ECP L above libecpint's `LIBECPINT_MAX_L` (8 since v1.1.0) |
| RMP2, RCCSD, CASSCF with an ECP; MP2 gradients (`docs/SPHERICAL_MP2_GRADIENTS.md`) | |
| RKS/UKS energies and gradients, TDDFT, KS stability | |
| SAD guess, full point-group symmetry, checkpoint restart (core counts since v8), FCIDUMP | |

## Validation

All references are PySCF 2.13.0 with the basis (and ECP) parsed from Planck's
own GBS file, at Planck's CODATA 2018 Bohr:
`tests/pyscf/def2_rhf_references.py` (all-electron),
`tests/pyscf/def2_ecp_references.py` (ECP; it converts the Gaussian94 ECP
block, which PySCF's reader skips), `def2_ecp_post_hf_references.py` and
`def2_ecp_dft_references.py`.

**Energies and integrals.**

| case | ECP | Planck − PySCF (Eh) | max ‖ΔV‖ |
|---|---|---|---|
| water/def2-SVP | — | 0 | |
| water/def2-QZVP (g shells) | — | 0 | |
| H2S/def2-TZVP | — | 0 | |
| SiH4/def2-SVP | — | 0 | |
| ZnCl2/def2-SVP (`tol_eri` 1e-12) | — | 0 | |
| HI/def2-SVP (smoke) | I, 28e | 0 | 1.6e-11 |
| HI/def2-TZVP, SAD, `use_symm` | I, 28e, f shells | 0 | 6.3e-11 |
| AgCl/def2-SVP (`tol_eri` 1e-12) | Ag, 28e | 0 | 1.3e-9 |
| PdCO/def2-SVP, SAD | Pd, 28e | 5e-10 | 4.2e-10 |
| AuH·H2O/def2-SVP, C1 | Au, 60e | 2e-10 | 9.2e-10 |

‖ΔV‖ compares Planck's dumped Cartesian V_ne + U against PySCF's
`int1e_nuc + ECPscalar`, element by element, after normalizing both by
√diag(S) (run the script with a dump directory and case name). All energies
are pinned at 1e-9 (the two Cl cases at 5e-10).

**Post-HF** (HI/def2-SVP):

| case | Planck | PySCF |
|---|---|---|
| `hi_rmp2_def2svp_ecp` E_corr | −0.1434184969 | −0.1434184970 |
| `hi_rccsd_def2svp_ecp` E_corr | −0.1558820405 | −0.1558820405 |
| `hi_casscf_def2svp_ecp` CAS(2,2) H–I σ/σ* | −297.2376744585 | −297.2376744586 |
| `hi_cation_uhf_def2svp_ecp_stability` λ_min | −7.3e-12 | the Π zero mode |

**DFT** (`def2_ecp_dft_references.py`, matched 150 × 590 grid):

| case | Planck vs PySCF |
|---|---|
| `hi_rks_pbe_def2svp_ecp` (smoke) | every printed digit (−298.2788754666) |
| `auh_h2o_rks_b3lyp_def2svp_ecp_gradient`, C1 | ≤ 2.4e-10 Ha/Bohr, all 15 components, against corrected PySCF (Findings); fourth-order energy FD 1.6e-8 |
| `hi_cation_uks_pbe_def2svp_ecp_stability` | λ_min +2.3e-9 vs −1.4e-8, both the π-hole zero mode; energy 2e-10 |
| `hi_rks_b3lyp_def2svp_ecp_tddft` (Casida) | every printed digit, roots and oscillator strengths |

HI⁺ never meets a tight density tolerance, in either code: the hole sits in a
degenerate π pair whose mix is free, so the density wanders while the energy
holds to 1e-10. Its inputs use `tol_density 1e-6`.

**Restart, FCIDUMP and boundaries.**

| case | what it pins |
|---|---|
| `hi_rhf_def2svp_ecp_fcidump` (smoke) | NELEC 26; HOMO is orbital 13 at −0.384222 (PySCF's). PySCF reading the file reproduces its ECP RHF energy to 2e-12, from the reference determinant and from an RHF solved on the file (`def2_ecp_references.py --fcidump`) |
| `hi_rhf_def2svp_ecp_projection_refused` (smoke) | a 3-21G checkpoint (all-electron iodine, 54 electrons) is not projected into def2-SVP (26), and the fallback converges to PySCF's energy |
| `hi_rhf_def2svp_ecp_restart_full` | `guess full` from a v8 ECP checkpoint converges in 2 iterations to the same energy |

**Gradients.** PySCF references are `mf.nuc_grad_method()` on the same
loader; geomopt against `geometric_solver`, frequencies against central
differences of PySCF analytic gradients (1e-3 Bohr):

| case | Planck − PySCF |
|---|---|
| `planck-ecp-gradient-fd` (ctest): tr(D U) FD vs analytic, random D, HI SVP/TZVP/QZVP, I2/TZVP, AuH·H2O/SVP | ≤ 4e-9 relative (not PySCF) |
| `hi_rhf_def2svp_ecp_gradient` (smoke) | every printed digit; also pins the parsed ECP line |
| `auh_h2o_rhf_def2svp_ecp_gradient`, C1, 15 nonzero components | ≤ 3e-8 Ha/Bohr |
| `auh_h2o_rhf_def2svp_ecp_gradient_fd` (extended): vs Planck energy FD | 1.6e-7 Ha/Bohr (three-point FD truncation) |
| `hi_cation_{uhf,rohf}_def2svp_ecp_gradient` | energy and gradient, every printed digit |
| `hi_rhf_def2svp_ecp_geomopt` | E_opt 1.6e-9 Eh (r 1.60180 vs 1.60186 Å at Planck's default max\|g\| 2.7e-5) |
| `hi_rhf_def2svp_ecp_freq` | 2421.83 vs 2421.80 cm⁻¹ |

## How it works

**Split by element.** H–Kr def2 is all-electron and needed only basis files.
Rb onward needs ECPs. def2 is defined for spherical functions, so it needed spherical DFT
(`docs/SPHERICAL_DFT.md`) before `planck-dft` could run it.

**Data.** BSE's Gaussian94 output appends an ECP block per element: the core
count, then the local channel U_L and the semilocal channels U_l − U_L (already
differences), each a list of `(n, ζ, d)` terms d·r^(n−2)·e^(−ζr²). An ECP
channel carries a radial power that `Shell` does not, so ECPs are stored per
atom beside the shells (`ECPPotential` on `Basis::_ecps`, `src/base/types.h`)
rather than as a `Shell` variant, with `n` kept as written.

**Pipeline.**
1. `detail::read_gbs` returns shells and ECP blocks; `read_gbs_basis` stores
   one `ECPPotential` per non-ghost atom (`make_ecp_potential`).
2. `Calculator::sync_ecp_core_electrons()` copies the core counts to
   `Molecule::ecp_core_electrons`, so `nuclear_charge(a)` = Z − n_core and
   every electron count, which goes through `total_nuclear_charge()`,
   follows. Element lookups keep reading Z.
3. `HartreeFock::ECP::_compute_ecp` (`src/integrals/ecp.cpp`) builds the
   Cartesian U matrix with libecpint. libecpint takes `n` in the file
   convention and treats the largest-l channel as local, so U_L goes in at
   l = L. It integrates bare monomials, so coefficients go in as
   (c_p N_c) N_p and `_component_norm` is applied per element afterwards;
   both enumerate Cartesian components xx, xy, xz, …
4. `_compute_potential` (`src/integrals/base.h`) returns V_ne + U, and every
   H_core build calls it: both HF driver paths,
   `rebuild_basis_dependent_state` (so geometry steps inherit it), the DFT
   driver, counterpoise fragments, and SAD.
5. SAD attaches each element's ECP to its atomic basis and runs the atom with
   Z − n_core electrons. PCM's nuclear potential and counterpoise fragments
   use the reduced charges.
6. Checkpoint version 8 stores each atom's core count after its atomic number
   (`src/io/checkpoint.cpp`, `tools/chkdump.cpp`). Version 7 and older read as
   all zero, which is exact: ECP runs were refused before version 8. Loads and
   projections between different cores are refused. `chkdump` reports valence
   electrons and writes Z − n_core as the fchk "Nuclear charges", keeping Z as
   "Atomic numbers" (Gaussian's convention).
7. FCIDUMP needed no change: h_pq comes from `_hcore`, NELEC and ECORE from
   Z − n_core, so the file is a consistent valence-only Hamiltonian. No note
   about the removed core is written; the format has no field for it and
   nothing a reader computes depends on it.
8. Gradients: `ECP::_compute_ecp_gradient` contracts libecpint's shell-pair
   derivatives (`deriv = 1`; blocks Ax..Cz, each added to its own centre's
   atom) with the lifted Cartesian density, binned in fixed order.
   `Gradient::one_electron_gradient` adds it as `OneElectronGradient::ecp`,
   inside `core()`, so every gradient (RHF, UHF, ROHF, RKS, UKS, MP2, DH) and
   the geomopt/frequency loops built on them inherit it; the inner loops
   re-read the basis, so the ECP centres move with their atoms.
   `describe_ecps` checks basis L + 1 ≤ `LIBECPINT_MAX_L` for every
   non-single-point run.

What needed no change: SCF, MP2, CC, CASSCF/RASSCF and PCM consume H_core and
an electron count. Full point-group symmetry needed no change either: its
skeleton covers only the two-electron Fock build, and H_core is built in full.
Population analyses show fewer core electrons on ECP atoms, as expected.

**Boundaries.** Fail cleanly, never return an incomplete answer:
`describe_ecps` refuses basis L (+1 for
derivatives) or ECP L above libecpint's `LIBECPINT_MAX_L` (5), which libecpint
only asserts (and asserts are off in Release).

**Debugging ECP integrals.** Compare against PySCF (`mol.intor('ECPscalar')`),
and when the two disagree, against a brute-force radial × Lebedev integral
around the ECP centre. That third answer located the libecpint bug below.

### Library: libecpint

| option | for | against |
|---|---|---|
| **libecpint** (C++) via `ExternalProject` — taken | complete type-1/type-2 integrals and first and second derivatives; used by Psi4 | a new dependency |
| native | no dependency | type-2 integrals are the hard part of ECP work (angular projection, radial quadrature with screening); long validation tail |

The integrals and their derivatives are the risky part, and libecpint has
them. This superseded an earlier `ECP_SUPPORT_SCOPE.md` plan for a native
engine (merged here and deleted). Build details:
- pinned to upstream `master` `436d9c48` (2026-11-12): PR #81, which fixes
  seven type-2/quadrature defects, our 6-digit constants among them, squashed
  on top of #78 (efficiency, shell-pair screening). Until then Planck pinned
  the PR head on the fork (`loriab/libecpint` `4e8767fc`); upstream deleted
  that branch on merge, so a fresh clone could not fetch it. The repin moved
  no printed energy or gradient (Findings);
- repinned to v1.1.0 (`d7966f19`, 2026-11-18) on 2026-11-21: per-thread
  caches make a shared `ECPIntegral` safe again (#82 closed), L ≤ 8, and no
  Faddeeva/pugixml dependency. Planck went back to one shared engine. All 31
  ECP cases pass at four threads and `planck-ecp-gradient-fd` at 1/4/8;
- from #78 until v1.1.0, one `ECPIntegral` per OpenMP thread, because #78
  made a shared one race (Findings);
- built with Planck's C++ compiler, because its API passes `std::vector` and
  a libc++ build would not link against libstdc++;
- linked privately by the `planck_ecp_*` libraries, the only targets that
  compile `ecp.cpp`, so their consumers receive neither its headers nor its link
  line ([BUILD_SHARED_OBJECTS.md](BUILD_SHARED_OBJECTS.md)). This replaces the
  original global link setting.

Licence (checked 2026-10-26; not legal advice): libecpint is MIT (Copyright
2021 Robert A. Shaw) and bundles Faddeeva (MIT); pugixml is disabled in
Planck's build and GoogleTest is for its own tests. Compatible with Planck's
PolyForm Noncommercial licence. The notice travels with the fetched source,
and `CMakeLists.txt` installs it with the binaries as
`share/doc/planck/libecpint-LICENSE`. The def2 files and ECP blocks come from
the Basis Set Exchange (BSD-3-Clause), each keeping its BSE header, which
carries the citation.

## Findings on the way

**The Å→Bohr constant was 7.2e-8 off its own reciprocal (step 1b).** The
first def2 gates landed at 4e-10..1.3e-8 from PySCF. The first guess, f
shells, did not fit: water/def2-SVP has no f functions and missed at 3.7e-9,
while H2S/def2-TZVP, which has one, was at 1.5e-9. Nuclear repulsion settled
it: water E_nn differed by 6.6e-7 Eh (Planck 9.1895344241, PySCF
9.1895337629). `src/base/tables.h` paired `BOHR_TO_ANGSTROM = 0.529177210903`
(CODATA 2018) with `ANGSTROM_TO_BOHR = 1.8897259886`, an older literal 7.2e-8
smaller than the reciprocal — exactly the relative E_nn gap — so every
Ångström input ran at a geometry 7.2e-8 too small. PySCF at Planck's Bohr
coordinates reproduced four cases to every printed digit before the fix. Now
`ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM`, and three copies of either
literal (`types.h`, two RI tests) use the constants. PySCF defaults to the
CODATA 2010 Bohr (3e-11 away), so the reference scripts pass
`unit=0.529177210903`. Ruled out on the way: SCF convergence (both codes
unchanged at tighter tolerances; PySCF also at `direct_scf_tol` 1e-16). Suite
impact: 26 extended and 10 core cases pinned to Planck's own past output
moved 2e-9..1.9e-7 Eh and were re-pinned; water SA-2 CASSCF moved from 3.6e-8
to 1.1e-8 off PySCF's SAD-start minimum. Four FD drivers
(`tests/{hf,dft,rmp2}_gradient_fd.py`, `dh_channel_fd_audit.py`) kept a third
literal, 1.8897261254535, until step 5; it only scales their displacement by
4e-10, and all their cases pass after the fix.

**The nuclear-charge audit missed six electron counts (steps 2, 4b).** Step 2
switched 16 of 46 direct `atomic_numbers[...]` reads to `nuclear_charge()`
(nuclear repulsion and its gradient, the nuclear-attraction derivative,
gradient electron counts, multipole nuclear charges); with ghost atoms the
gradient and multipole code had been counting the ghost's charge. The other
30 are element lookups, printing, IO, symmetry matching or counterpoise
copying. But six `Σ atomic_numbers` loops were not indexed reads and escaped
it: two in the HF MO printout (HI marked 27 orbitals occupied instead of 13)
and four in `src/dft/driver.cpp` (KS electron counts and the grid-integration
check). All use `total_nuclear_charge()` now. That fix did not cover every
sum: the KS stability sweep (`docs/KS_STABILITY.md`, `100675e4`) found
**eleven more** Σ `atomic_numbers` counts:
- stability;
- `rhf_response.cpp` ×2, `mp2_internal.cpp` ×2;
- CC `common.cpp`;
- FCI, CASSCF;
- the KS SCF scaffold, RKS/UKS TDDFT.

They escaped because some were written as `atomic_numbers.cast<int>().sum()`
and some as range-for loops, and neither matches a search for indexed reads
or for `for (auto Z`. Consequences:
- **HI/def2-SVP RMP2 gave E_corr −0.0059849856 against PySCF −0.1434184970,
  with no warning.**
- HI⁺ UHF stability reported a −0.19 instability that is really the Π zero
  mode.

`grep -rn atomic_numbers src | grep -E 'sum|for \('` now matches only the
JSON writer, which prints the atomic numbers. **Audit sums as well as indexed reads, in every spelling.**

**BSE writes the ECP headers uppercase (step 3).** The ECP section uses `RB 0`
and `RB-ECP` while the shells use `Rb`; the case-sensitive lookup failed
every def2 run. The reader normalizes symbols. SAD then still failed: it had a
private copy of the GBS reader. The copy is deleted (−123 lines), and SAD uses
the shared reader.

**libecpint's generated kernels carried 6-digit constants (step 4).** The first
matrix check missed PySCF by up to 1.9e-7, on H–H elements only (both shells
off the iodine centre); the HI energy was 2.3e-8 off. Five eliminations:
1. a brute-force radial × Lebedev integral agreed with PySCF to 12 digits, so
   PySCF was right;
2. libecpint's local and d channels matched; its s and p projectors did not;
3. the error did not move in any digit with 4× radial grids or a tighter
   threshold;
4. libecpint's Bessel table and Gauss–Chebyshev quadrature were each exact to
   ~1e-14 alone;
5. against an exact 1-D integral, every off-centre type-2 integral was too
   large by the same 1 + 2.09e-6 for every exponent and power of r; on-centre
   integrals were exact.

A constant relative factor is a constant: libecpint's generator writes the
type-2 angular prefactors into its `Q*.cpp` kernels at default stream
precision, `157.914` for 16π² = 157.91367…, and 157.914 / 16π² = 1 + 2.09e-6.
Planck patched the generator to 17 digits at fetch time (now carried by
PR #81, so the patch is deleted). After it, the
matrices agree to ~1e-11 relative and HI to every printed digit. **When two
codes disagree, build a third answer that shares nothing with either; and a
relative error that is the same for every input is a wrong constant.**

**A failed spherical projection diverged (step 4b).** Gating the ECP refusal
exposed an older bug: when cross-basis projection failed for any reason, the
driver switched to the core guess but kept the Cartesian S and H_core the
projection branch had computed, while the working basis was spherical. The
SCF ran on matrices of the wrong basis (HI: no convergence in 50 iterations).
No test had ever made a spherical projection fail. The fallback now lets the
normal one-electron block rebuild them.

**Stock libecpint's derivatives are wrong past def2-TZVP (step 5a).** No
release since v1.0.7 (2021); the pin, `95203c68`, is upstream HEAD, and the
"derivs being implemented" header comment is stale. `planck-ecp-gradient-fd`
(tr(D U) FD vs `_compute_ecp_gradient`, random D, five-point, basis re-read at
each displacement) on the pin: HI/def2-SVP and -TZVP agree to 7e-10 relative;
I2/def2-TZVP misses by 2.6e-7 and HI/def2-QZVP by 4.6e-5, the latter the same
at every step (a wrong derivative), while AuH·H2O worsens as h shrinks
(non-smooth U(R)). Open upstream PR #81 (loriab, `4e8767fc`, on top of the
pin) fixes seven type-2/quadrature defects, the first being our 6-digit
constants; against it all five cases pass at ≤4e-9 relative (h = 1e-3, 2e-3).
A ~1e-10 step in U(R) remains for AuH·H2O at h = 5e-4. The maintainer
acknowledged the PR on 2026-11-04 but warned review will be slow.
**Decision (2026-11-04): pin `LIBECPINT_GIT_TAG` to the PR head on the fork**
(`CMakeLists.txt`) and delete `cmake/patch_libecpint.cmake`, whose fix the PR
carries. All ten `*_ecp` cases pass unchanged at their 1e-9/2e-9 pins.

**The merge broke fresh clones, and its other half broke threading
(2026-11-16).** #81 merged on 2026-11-12 as a squash on top of #78, and
upstream deleted the fork branch, so a clean configure failed ("unable to
read tree (4e8767fc…)"); only build trees with a fetched copy still worked.
Repinned to `436d9c48` on `robashaw/libecpint`. With it, 26 of 31 ECP
regression cases failed at four threads, energies included, while every case
passed at one: #78 moved two `RadialIntegral` work vectors into `mutable`
members written by `const` methods, and Planck shared one `const
ECPIntegral` across its OpenMP shell-pair loops. A standalone reproducer
(shared engine vs serial, 528 shell pairs) gives 8.7e2 / 1.7e4 maximum
differences for integrals / derivatives at four threads on `436d9c48` and 0
on `4e8767fc`. Fixed on Planck's side by constructing one engine per thread
in `_compute_ecp` and `_compute_ecp_gradient`, and reported upstream with
the reproducer (robashaw/libecpint#82). After it, all 31 ECP cases and
`planck-ecp-gradient-fd` at 1, 4 and 8 threads pass, and HI/def2-SVP,
HI/def2-TZVP, PdCO and AuH·H2O (energy and all 15 gradient components) are
identical to the old pin to every printed digit: #78's screening changes
moved nothing these gates can see. **A const method is a promise the library
can withdraw; share a library object across threads only when its contract
says so, and keep one test that runs the threaded path on a hard case.**

**The CCSD gap was a Planck RCCSD bug, not the ECP.** HI/def2-SVP CCSD sat
7.4e-8 from PySCF after both were converged tightly, and the all-electron
control HBr/def2-SVP was *worse* (1.1e-6), so the ECP was ruled out first.
The doubles residual was missing the `F_me` corrections of Stanton–Gauss
(`F_be − ½ t_m^b F_me`, `F_mj + ½ t_j^e F_me`). They vanish only when T1
does, so the error is O(t1² t2) and grows with system size. The two existing
CCSD gates moved 6e-7 and 1.4e-6 on the fix: they had been pinned to Planck's
own output. **A control with the suspected cause removed is what moves the
search off it.**

**The Cl offsets were integral screening.** ZnCl₂ and AgCl sat 1.1–1.2e-9
from PySCF, the only cases not matching every digit. At Planck's default
`tol_eri` 1e-10 that is screening accumulated over a 600–2700 Eh energy; at
1e-12 or 1e-14 both match PySCF exactly, and PySCF does not move between
`direct_scf_tol` 1e-13 and 1e-16. Both inputs set `tol_eri 1e-12`.

## How it landed

| step | commit | what |
|---|---|---|
| 1 | `6e5f191a` | def2-SVP/-SVPD/-TZVP/-TZVPP/-QZVP files (H–Kr, later H–Rn); five all-electron PySCF gates. RI fitting sets came with RI-JK (`docs/RI_JK_ROUTINE.md` step 1) |
| 1b | `4ca06045`, `aedff720` | Å→Bohr constant fixed; suite re-pinned |
| 2 | `2d3956e5` | 16 physical `atomic_numbers` reads → `nuclear_charge()` |
| 3 | `99f142d1` | ECP parsing and storage; Z − n_core reaches the electron counts |
| 4 | `749c8355` | ECP integrals in H_core via libecpint; SAD/PCM/counterpoise; precision patch |
| 4b | `2c9009f0` | checkpoint v8 core counts; FCIDUMP checked; spherical projection fallback; six Σ Z counts |
| 5a | `b7962015` | `_compute_ecp_gradient`, `planck-ecp-gradient-fd`; libecpint pinned to PR #81 (Findings) |
| 5 | — (working tree) | ECP term in `one_electron_gradient`; refusal lifted; RHF/UHF/ROHF gradient, geomopt, freq gates |
| — | `100675e4` | eleven more Σ Z electron counts (found by the KS stability sweep); RMP2 with ECPs now correct |
| 6 | `195399ce` | DFT with ECPs (refusal lifted; PySCF ECP grid-response defect found) |
| — | working tree | post-HF gates (RMP2, RCCSD, CASSCF); Cl offsets explained; RCCSD F_me fix |

## Open outside Planck

- **PySCF's DFT gradient was wrong on ECP atoms** up to v2.15.0; the fix is upstream
  (`docs/PYSCF_ECP_GRID_RESPONSE_SCOPE.md`). Planck's reference script corrects it at
  runtime until the pinned PySCF carries the fix.

## Out of scope

Spin-orbit ECP terms, all-electron relativistic Hamiltonians (X2C, DKH).
