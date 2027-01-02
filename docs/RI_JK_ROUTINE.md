# What can RI-JK run in HF and DFT, and how was each piece validated?

Answered 2026-11-16 (opened as a scope 2026-11-10). Status lives in
`vault/Status/`. This doc is about correctness and reach, plus the speed
items RI-JK could not do without (B0, G6); the rest of the speed work (BLAS,
RI-K from C_occ) is `docs/ERI_FOCK_BLAS_SCOPE.md`.

## Answer

**Everything routine: HF, and pure, global-hybrid and range-separated DFT.**
With `scf_ri_jk`, every one of these equals PySCF density fitting to
every printed digit on its gate molecules, Cartesian and spherical:

- **HF** (RHF, UHF, ROHF): energies, SOSCF, stability, analytic gradients,
  geometry optimization and frequencies; heavy elements with ECPs included.
- **Kohn-Sham** (RKS, UKS), pure, global-hybrid and range-separated (erf)
  functionals: energies, SOSCF, stability, analytic gradients and geometry
  optimization. Range-separated gradients through an erf fit are within
  5e-9 of PySCF, whose DF gradient misses its own energy there; Planck's
  matches its own energy FD (step 18).

With a JKFIT set the fitting error is ≤ 2.2e-5 Eh per atom
(def2-universal-JKFIT) and ≤ 1.5e-5 (cc-pVTZ-JKFIT), 40–60× below the MP2
RIFIT set.

**Refused by name**, each for a stated reason: range-separated double
hybrids, PCM and counterpoise with RI-JK in `planck-dft`; PCM derivatives with RI-JK in
`hartree-fock`; and a correlated gradient on RI-JK orbitals (its
HF-reference terms would also have to be fitted). Point-group symmetry works
with RI-JK (SAO blocking, the symmetry-unique Hessian columns), but the fitted
Fock build does not fold symmetry orbits, so the full point-group ERI reduction
is not enabled under RI-JK.

RI-MP2, which shares the fitting cache, came along: its gradient meets its
own energy FD in both bases (`docs/RI_MP2_GRADIENT_RESPONSE.md`), its
frequencies are gated (step 8), and its gradient no longer builds the nao⁴
AO pair density (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`).

| | Status |
|---|---|
| RHF / UHF / ROHF energy, Cartesian and spherical | **Done**, = PySCF (steps 0, 2, 5) |
| JKFIT fitting sets (def2-universal, cc-pVTZ) | **Done** (step 1) |
| Spherical auxiliary basis for spherical runs | **Done** (`docs/RI_SPHERICAL_AUX.md`) |
| Heavy elements, ECPs, aux L = 6 | **Done**, AgCl = PySCF (step 5a) |
| SOSCF, stability | **Done**, eigenvalues = PySCF DF (step 4) |
| Streamed RI derivative contraction | **Done**, shared with RI-MP2 (step 7) |
| RI pair factors cached per geometry (B0) | **Done** (step 11) |
| RI-MP2 frequencies | **Done** (step 8) |
| RI-JK RHF/UHF/ROHF gradient, geomopt, frequencies | **Done**, = PySCF, Cartesian and spherical (steps 9–10, 16) |
| `planck-dft` pure and global-hybrid energies (RI-J, RI-K) | **Done**, = PySCF (steps 12–13) |
| `planck-dft` SOSCF, stability | **Done**, eigenvalues = PySCF DF (step 14) |
| `planck-dft` gradients, geomopt (RKS, UKS) | **Done**, = PySCF, Cartesian and spherical (steps 15–16) |
| RI 3c/2c integral and derivative loops threaded (G6) | **Done**: benzene 6-31G* RI-JK gradient 27.4 → 7.9 s, RI-MP2 51.1 → 28.4 s (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`) |
| RI-MP2 gradient without the nao⁴ AO pair density | **Done**: factored pair density; benzene 6-31G* direct-SCF peak 2137 → 332 MiB (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`) |
| RI-MP2 gradients at the FD floor; spherical RI-MP2 gradients | **Done** (`docs/RI_MP2_GRADIENT_RESPONSE.md`): 1.1–1.5e-7 against its own energy FD, Cartesian and spherical |
| `planck-dft` range-separated energies (attenuated fits) | **Done**, = PySCF (step 17) |
| `planck-dft` range-separated gradients, geomopt, SOSCF, stability | **Done** (step 18): erfc = PySCF to 3e-11; erf fit = own energy FD to 4e-10, PySCF within 3e-9 |
| Full point-group ERI reduction | Not enabled under RI-JK (SAO blocking and symmetry otherwise work). The refusal meant for it was dead code, read before the flag was set, and a direct SCF built the exact skeleton ERI for nothing; fixed with the A2 transition ([CALCULATION_STATE_OWNERSHIP.md](CALCULATION_STATE_OWNERSHIP.md)) |

## How `scf_ri_jk` is wired

The RHF/UHF/ROHF loops in `src/scf/scf.cpp` call `build_ri_fock_rhf/uhf`
(`src/post_hf/ri/ri_eri.cpp`) instead of the dense or direct Fock build. The
fitting set is `mp2_ri_basis`, and RI-JK and RI-MP2 share one fitting cache
(`_ri_aux_basis`, the 2c metric factor, the 3c tensor), which invalidates
itself when the geometry moves. The RI builders take and return
working-basis matrices: `compute_3c_eri` already transforms the orbital
indices to the spherical working basis.

The boundaries: the RI-JK gate in `src/scf/capabilities.cpp` (derivative workflows
with correlation or PCM; the full point-group operations are not built under
RI-JK, `enable_symmetry_blocking`), and `validate_functional_support`
in `src/dft/capabilities.cpp` (range-separated double hybrids, PCM;
counterpoise in `src/dft/report.cpp`). Every SCF and KS gradient
takes its 2e term from `build_ri_scf_two_electron_gradient` under RI, and
`build_ri_two_electron_gradient` lifts the working-basis three-index density
to the Cartesian derivative loops, which are streamed and threaded over aux
shells. In `planck-dft`, `assemble_current_ks_potential` adds the RI J and K
in the working basis after projecting the other KS terms. HF SOSCF and
stability reach the fitted operator through `SCF::two_electron_fock`, the one
place the fitted/exact choice is made
(`docs/SCF_ORBITAL_HESSIAN_OPERATOR.md`); the KS orbital Hessian takes the
fitted J/K under RI (step 14). Post-HF methods (MP2, CC, CASSCF) on RI-JK
orbitals keep exact integrals, which is a legitimate combination.

## The pieces: measurements and the defects they found

The step numbers are cited by commits, tests and code comments.

### A gate for what existed (step 0)

Water, water⁺, C1 H2O2 and H2O2⁺, Cartesian 6-31G*, `scf_ri_jk` with
cc-pVDZ-RIFIT. All four equal PySCF `density_fit` to every printed digit,
with the orbital and auxiliary bases both read from Planck's GBS files
(`tests/pyscf/ri_jk_references.py`). Regression cases
`{water,water_cation,h2o2,h2o2_cation}_{rhf,uhf}_rijk_631gd`, core. No code
changed.

| Case | E (RI-JK) | E (exact) | fitting error |
|---|---|---|---|
| water RHF | −76.0076329813 | −76.0066326441 | −1.00e-3 |
| water⁺ UHF | −75.6043871772 | −75.6033570420 | −1.03e-3 |
| H2O2 RHF | −150.7554893339 | −150.7539338384 | −1.56e-3 |
| H2O2⁺ UHF | −150.3709559632 | −150.3692659085 | −1.69e-3 |

A false alarm on the way: PySCF's `1e` guess puts H2O2⁺ UHF on a saddle
0.023 Eh up, where Planck's `hcore` run is on the stable minimum (λ_min
+0.073). The reference script follows internal UHF instabilities before
comparing.

### JK fitting bases (step 1)

`basis-sets/def2-universal-JKFIT` (86 elements, H–Rn) and
`basis-sets/cc-pVTZ-JKFIT` (16 elements), from the Basis Set Exchange
(gaussian94). BSE has no cc-pVDZ-JKFIT; cc-pVTZ-JKFIT is the usual fit for
cc-pVDZ too. These are the first contracted auxiliary sets in the tree
(RIFIT is uncontracted). Planck equals PySCF `density_fit` with each set on
all four gate molecules to every printed digit. Fitting error against the
exact energy, Eh:

| Case | cc-pVDZ-RIFIT | def2-universal-JKFIT | cc-pVTZ-JKFIT |
|---|---|---|---|
| water RHF | −1.00e-3 | +2.67e-5 | +1.52e-5 |
| water⁺ UHF | −1.03e-3 | +1.95e-5 | +9.31e-6 |
| H2O2 RHF | −1.56e-3 | +8.94e-5 | +5.89e-5 |
| H2O2⁺ UHF | −1.69e-3 | +8.21e-5 | +5.54e-5 |

Gated by `{water_rhf,h2o2_cation_uhf}_rijk_jkfit_631gd`.

**No `scf_ri_basis` keyword, deliberately.** RI-JK and RI-MP2 share one
fitting cache, and `types.h` records one fitting basis per run as a decision
("splitting it into two keywords would let them silently disagree"). A JKFIT
set already works through `mp2_ri_basis`. A separate keyword is worth it only
for a run that wants RI-JK and RI-MP2 each with its own set, and that needs a
second cache, not just a field.

### Spherical, by lifting the refusal (step 2)

Neither planned route was needed. `compute_3c_eri` already transforms the
orbital indices of (μν|Q) to the spherical working basis, so the fitted
factors, `build_ri_j`/`build_ri_k` and both Fock builders already worked in
the working basis. The refusal in `hf_driver.cpp` was the only obstacle. A
lift inside the Fock builders was written first and reverted before it ran:
it would have applied the Cartesian→spherical transform twice.

The fitted aux was then made to follow `basis_type`, as PySCF's follows
`mol.cart` (`docs/RI_SPHERICAL_AUX.md`). All four gate molecules equal plain
PySCF `density_fit` to every printed digit (def2-universal-JKFIT, spherical
6-31G*; `*_rijk_spherical_631gd`, core). Fitting errors 1.6e-5 to 9.3e-5 Eh.

Found on the way: spherical water⁺ UHF from `hcore` lands on a saddle
(λ_min −0.072, RI and exact alike, 0.072 Eh up). That input uses `guess sad`.

### Why the exact-integral gradient was refused first (step 3; lifted by 9, 10 and 16)

`calculation gradient` with `scf_ri_jk` used to return the exact-integral
gradient at the RI orbitals. Water RHF, def2-universal-JKFIT: it missed a
central-difference gradient of the RI energy by **9.9e-6 Ha/Bohr**, inside
the default geometry-optimization threshold (3e-4), so silent; with the MP2
RIFIT set (fitting error ~50× larger) it approaches it, and frequencies
inherit it. The `hf_driver.cpp` gate then refused gradient, geomopt,
frequency, geomoptfreq and imaginaryfollow, naming the reason, until the
fitted gradient existed. Lifted by steps 9–10.

### SOSCF and stability use the fitted operator (step 4)

Before, RHF SOSCF rebuilt the full AO ERI tensor at every step for its CPHF
Hessian, UHF SOSCF used exact direct J/K, and stability diagonalized the
exact Hessian at the RI orbitals, ~1e-6 off the fitted one. Both now use
machinery RI-MP2 already had:

- The CPHF builders (`rhf_response.cpp`, `uhf_response.cpp`) take their
  fitted route under `RI::fitted_response(calc)` = `mp2_use_ri || scf_ri_jk`.
  (Since replaced: the orbital-Hessian operator applies
  `SCF::two_electron_fock{,_uhf}`, which is fitted under `scf_ri_jk` alone;
  the `mp2_use_ri` half was the RI-MP2 gradient defect,
  `docs/RI_MP2_GRADIENT_RESPONSE.md`.)
- Stability (`stability.cpp`) reads its MO blocks through `transform_eri_ri`
  under `scf_ri_jk`. It keys on `scf_ri_jk` alone, because it analyses the
  SCF operator, which RI-MP2 does not change.

Water RHF (def2-universal-JKFIT): the three eigenvalues equal PySCF's
stability analysis on `mf.density_fit()` to the 7 printed digits (real
internal 0.3825292 = PySCF 1.5301167/4, complex 0.3534208, triplet
0.3084010). H2O2⁺ UHF: 0.07322713 = PySCF `uhf_internal` 0.14645447/2. SOSCF
reaches the RI energy, and neither log builds the AO tensor. Gated by
`{water_rhf,h2o2_cation_uhf}_rijk_soscf_stability_631gd` (core); the old code
fails both.

### ROHF, one branch (step 5)

The refusal said the Roothaan Fock "is not wired", but `run_rohf` builds the
same (Ga, Gb) as UHF before assembling the effective Fock. It now primes the
RI cache and calls `build_ri_fock_uhf`, as UHF does. Water⁺ ROHF,
def2-universal-JKFIT, equals PySCF `ROHF(...).density_fit()` to every
printed digit, Cartesian (−75.5989675667) and spherical (−75.5972324349);
fitting errors 1.9e-5 and 1.6e-5 Eh. `water_cation_rohf_rijk{,_spherical}_631gd`,
core.

### Heavy elements, ECPs, aux L = 6 (step 5a)

Recorded in `vault/Status/Completion.md` as "step 8a", from an earlier
numbering. def2-universal-JKFIT carries i functions (L = 6) for the
transition metals and heavier (Zn, Ag, Au, …); iodine stops at h, so HI would
not have tested L = 6. AgCl, def2-SVP with the Ag ECP, spherical: two l = 6
aux shells, 383 aux functions; equals PySCF `density_fit` (ECP and bases from
Planck's GBS) to every printed digit, −605.4799497321, fitting error 4.9e-5
Eh. `agcl_rhf_rijk_def2svp_ecp`, core. No code changed.

### Why `planck-dft` refused `scf_ri_jk` first (step 6; lifted by 12–18)

The keyword was parsed in the shared `io.cpp`, but nothing under `src/dft/`
read it: a KS input with `scf_ri_jk true` ran exact integrals and said
nothing. `DFT::Driver::run` then refused it by name until step 12 began to wire it
in.

### Streamed RI derivative contraction (step 7)

`compute_3c_eri_deriv` stored 3·natoms matrices of npair × naux, and
`compute_2c_eri_deriv` 3·natoms of naux × naux, before
`build_ri_two_electron_gradient` contracted them. At a routine size (20
atoms, nb = 300, naux ≈ 1500 JKFIT) dJ alone is ≈ 32 GB.

Each class now has one loop, `for_each_3c_deriv` / `for_each_2c_deriv`
(`ri_eri.cpp`), that hands every derivative element to a callback.
`build_ri_two_electron_gradient(calculator, gamma3, x_proj, bra_prefolded)`
contracts through them and stores nothing beyond natoms × 3. The
stored-tensor functions are thin scatters over the same loops, kept for the
FD test (`planck-ri-3c-derivative-fd`) and as an oracle. The loops check only
that the aux basis is loaded, not `mp2_use_ri`, so RI-JK can call them. RI-MP2
and RI-UMP2 (`mp2_gradient.cpp`) use the streamed form.

`planck-ri-two-electron-gradient` compares the streamed contraction with the
stored-tensor formula: 1.4e-14 on values ~2.6; weakening the metric ½ by
0.02 % fails it (6.7e-5). RI-MP2/UMP2 gradients and the RI-MP2 geomopt are
identical to the printed digits before and after (one kcal/mol digit moves
at 8e-13). The memory saving shows only on an RI-JK gradient, because the
RI-MP2 path still holds its own nao⁴ `dm2buf`; step 9 measures it.

### RI-MP2 frequencies (step 8)

No new code: the semi-numerical Hessian runs the RI-MP2 gradient through
`Opt::run_scf_gradient`, the per-geometry step geometry optimization already
uses, and the RI cache invalidates when the geometry moves. The frequency
guard in `hf_driver.cpp` is gone, and the RI-MP2 workflow gate admits
frequency, geomoptfreq and imaginaryfollow for RHF and UHF.

PySCF 2.15.0 still has no DF-MP2 gradient, so the reference
(`tests/pyscf/ri_mp2_frequency_references.py`) builds one as a fourth-order
FD (1e-3 Bohr) of the RI-MP2 energy (dense SCF + DF-MP2, aux from Planck's
GBS), then central-differences it at Planck's h = 5e-3 Bohr. A plain second
difference of the energy has a different O(h²) error and was 0.08 cm⁻¹ off
at the same step (1480.52 against 1480.60; 1480.70 at h = 1e-3), which is why
the reference uses Planck's own scheme.

| Case | Reference, cm⁻¹ | Planck |
|---|---|---|
| water RI-RMP2/STO-3G | 1480.60 / 5000.85 / 5418.23 | identical |
| water⁺ RI-UMP2/STO-3G | 1347.72 / 4689.10 / 4868.83 | 1347.73 (last digit), rest identical |

RI-MP2 energies equal to every printed digit. Gated by
`water_ri_rmp2_freq_sto3g` (was `water_ri_rmp2_freq_rejected`) and
`water_radical_cation_ri_ump2_freq_sto3g`, ±0.05 cm⁻¹. With the RI cache
invalidation disabled, both fail by up to 41 cm⁻¹. All 33 RI regression
cases pass.

### RI-JK gradient, RHF, Cartesian (step 9)

Every SCF gradient takes its 2e term from `two_electron_gradient(gamma_fn)`,
which takes Γ quartet by quartet and cannot carry RI. One sibling,
`build_ri_scf_two_electron_gradient(calc, Pa, Pb, k)` (`ri_eri.cpp`), covers
the Γ all three references share, Γ = 2 Pt⊗Pt − 2k (Pa·Pa + Pb·Pb) (RHF:
Pa = Pb = P/2; k = 1 for HF, the exact-exchange fraction for a hybrid). It
forms

  γ3_{μν,Q} = Pt_μν c_Q − k (Pa X[Q] Pa + Pb X[Q] Pb)_μν,  c_Q = Σ Pt_λσ X_{λσ,Q},

that is Γ/2 against X = J V⁻¹, because `build_ri_two_electron_gradient`
returns ½ Σ G d(fitted ERI) and the SCF term is ¼ Σ Γ d. The closed-shell
builder (RHF, RKS), UHF and ROHF gradients call it under `_ri_jk` in place of
the exact 2e term; core/Pulay and V_nn are unchanged, since W comes from the
RI Fock the orbitals diagonalize.

**Found: V⁻¹ was formed explicitly.** `build_ri_x_pair_factors` (shared with
the RI-MP2 gradient) built X = J (L⁻ᵀL⁻¹). The first RI-JK gradient missed
its energy FD by 2.1e-6 Ha/Bohr with def2-universal-JKFIT and the two H atoms
differed by 3e-8, while every orbital basis with the uncontracted
cc-pVDZ-RIFIT set matched to 3e-8 (FD noise). Ruled out on the way: a pruned
metric (both sets take the Cholesky branch), the derivative integrals on a
contracted aux set (`planck-ri-3c-derivative-fd` with JKFIT: 1.3e-8, FD
floor), aux column counts (`nfit()` = `nfunctions` for Cartesian aux), and
the formula (PySCF's analytic DF gradient matches its own FD to 8e-11 on the
same setup). The cause is conditioning: the Cartesian JKFIT metric has cond
8e11 (RIFIT 7e8; spherical JKFIT 2e7). X is now two triangular solves,
Xᵀ = L⁻ᵀ(L⁻¹Jᵀ), the same factor the energy applies. RI-MP2 gradients use
the same function and stay inside their gates.

| Case (6-31G*, def2-universal-JKFIT) | Reference | Planck |
|---|---|---|
| water gradient | PySCF analytic (= its FD to 8.3e-11) | every printed digit |
| C1 H2O2 gradient, 12 components | PySCF analytic (= its FD to 2.2e-9) | every printed digit |
| water geomopt | PySCF geometric GAU_TIGHT, E_opt −76.0107180372 | identical |
| water frequencies | central differences of PySCF's DF gradient at 5e-3 Bohr: 1578.68 / 4585.52 / 4766.02 cm⁻¹ | identical |

Gated by `water_rhf_rijk_gradient_631gd` (was
`water_rhf_rijk_gradient_rejected`), `h2o2_rhf_rijk_gradient_631gd`,
`water_rhf_rijk_geomopt_631gd` (core) and `water_rhf_rijk_freq_631gd`
(extended); the explicit-inverse X fails the gradient cases by 100×. The
`hf_driver.cpp` gate admits derivative workflows for Cartesian RHF without
correlation (the MP2 gradient's reference terms assume exact integrals) or
PCM (not gated); `water_cation_uhf_rijk_gradient_rejected` marks the rest.
All 37 RI cases pass.

Memory: benzene 6-31G*/JKFIT (nb = 102, naux = 654) peaks at 243 MiB for the
whole gradient run; the stored derivative tensors of step 7 would have been
1.04 GiB on their own. 29 s, almost all in the serial derivative loops; after
G6 threaded them, 7.9 s (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`).

### RI-JK gradient, UHF and ROHF (step 10)

No code beyond the gate: the UHF and ROHF gradients already called step 9's
helper with (P_a, P_b), and ROHF needs nothing more because its
energy-weighted density comes from the spin Fock matrices the RI SCF stores.
The `hf_driver.cpp` refusal now covers spherical, correlated and PCM RI-JK
derivatives only.

| Case (6-31G*, def2-universal-JKFIT) | PySCF analytic vs its own FD | Planck |
|---|---|---|
| water⁺ UHF gradient | 4.9e-11 | every printed digit |
| water⁺ ROHF gradient | 8.5e-11 | every printed digit |
| C1 H2O2⁺ UHF gradient, 12 components | 1.4e-9 | every printed digit; Planck's own FD 3.7e-8 |

Gated by `water_cation_uhf_rijk_gradient_631gd` (was
`water_cation_uhf_rijk_gradient_rejected`),
`water_cation_rohf_rijk_gradient_631gd`, `h2o2_cation_uhf_rijk_gradient_631gd`
(core) and the new boundary marker
`water_rhf_rijk_spherical_gradient_rejected`. Forcing the closed-shell
shortcut (2 P_a X P_a, ignoring P_b) fails all three open-shell cases and
leaves RHF green. All 40 RI cases pass.

Found on the way, in the reference script only: PySCF's `1e` guess puts
H2O2⁺ UHF on a saddle, so the script follows the instability. Its
displaced-geometry SCFs then changed basin and its FD came out 1.18 off;
seeding them from the central density fixed that (1.4e-9). Its SCF also needs
more than the default 50 cycles to reach `conv_tol_grad` 1e-9.

### B0: the RI pair factors are cached (step 11)

`build_ri_j` and `build_ri_k` re-solved B = J V^{-1/2} from `_ri_j3c` on every
call, twice per SCF iteration (`docs/ERI_FOCK_BLAS_SCOPE.md` B0 measured it
at ~61 % of the RI-JK Fock build). The factors do not depend on the density.
`ensure_ri_3c_ready` now builds them once into `Calculator::_ri_pair_factors`
right after `_ri_j3c`, and `build_ri_pair_factors` returns a reference to
that cache; the five callers that copied it now bind a reference.

Invalidation, the risk the B0 scope named, uses the existing mechanism: the
factors are reset in the same block of `ri_invalidate_if_geometry_moved` that
clears `_ri_j3c`, and again whenever `ensure_ri_3c_ready` rebuilds the tensor.
`planck-ri-cache-invalidation` now also checks that, after the geometry
moves, the cached factors are the moved tensor with the metric applied
(Δ = 0). Removing both resets fails that test and the RI-JK geomopt and
frequency cases; either reset alone keeps them correct.

Benzene 6-31G*/def2-universal-JKFIT RI-JK energy, whole run: user time
4.3–4.5 s → 2.9 s (1.5×; setup included, so the Fock build gains more),
peak RSS unchanged (~184 MiB). Energies and every SCF iteration line are
bitwise identical. The unpacked per-aux B_Q (the other 8 %) is still built
per call; caching it would cost nb²·naux, twice the packed factors.

Found and fixed on the way: `planck-ri-3c-eri` failed its live PySCF
comparison of `compute_3c_eri` (native −1.22 against −0.0317 on O's second s
function). The integrals were right; the test compared different functions.
Since K1 (2026-10-25, `docs/ERI_KERNEL_VS_LIBCINT.md` §3) `read_gbs_basis`
drops redundant primitives from cc-pVXZ contractions, which keeps the span
but changes the contracted functions, while `scripts/export_ri_3c_pyscf.py`
parsed the raw GBS file. Every energy-level gate is span-invariant, so
nothing else noticed. The export script now mirrors
`drop_redundant_primitives` for the orbital basis (opt-in flag; the four
RI-MP2 benchmark scripts that import its loader compare energies and keep
the raw parse), and the test passes at 1e-10. The script itself was never
in the repository (`.gitignore` ignores `scripts/*` except an allowlist), so
on a fresh clone the test could not even find its oracle; it is now on the
allowlist.

### KS RI-J, pure functionals (step 12)

`assemble_current_ks_potential` skips the direct Coulomb build under
`scf_ri_jk` and, after the Cartesian-to-working projection of the other KS
terms, adds `build_ri_j` of the stored working density (alpha + beta for UKS)
to `coulomb`, `alpha` and `beta`. The SCF energy uses ½ Σ P·`coulomb`, so it
follows with no other change. The cache is primed there (a no-op after the
first call). The only other exact J/K builder in `planck-dft` was the KS orbital
Hessian (SOSCF, stability, TDDFT), refused then and fitted since (TDDFT 2027-01-01).

`validate_ri_jk_support` (next to `validate_workflow_support`, once the
functional is known) admits only pure-functional single points: hybrids,
double hybrids, every non-single-point workflow, SOSCF, stability and PCM
are refused by name, and counterpoise at the top of `DFT::Driver::run`.
Under `planck-mpi` every rank builds the whole RI J: correct, no speed-up.

| Case (6-31G*, def2-universal-JKFIT, unpruned 150 × 590) | PySCF RI | exact | Planck |
|---|---|---|---|
| water RKS PBE | −76.3126823494 | −76.3126584396 | every printed digit |
| water⁺ UKS PBE | −75.8534904952 | −75.8534653188 | every printed digit |
| water RKS PBE, spherical | −76.3107746348 | −76.3107325601 | every printed digit |

The 2.4–4.2e-5 Eh gap to the exact energy shows the RI branch is the one
running. Gated by `water_rks_pbe_rijk_631gd` (was
`water_rks_pbe_rijk_rejected`), `water_cation_uks_pbe_rijk_631gd`,
`water_rks_pbe_rijk_spherical_631gd`, and the markers
`water_rks_b3lyp_rijk_rejected` and `water_rks_pbe_rijk_gradient_rejected`
(the KS gradient would otherwise use exact J at RI orbitals, the step-3
defect). References: `tests/pyscf/ri_jk_dft_references.py`.

### KS RI-K, global hybrids (step 13)

The post-projection RI block in `assemble_current_ks_potential` now also adds
the exchange under `scf_ri_jk`: one `build_ri_3index_unpacked` shared by the
spins, `build_ri_k` unscaled, and the direct path's prefactors and energy
unchanged (RKS −½c K with E = −¼c tr(P K); UKS −c K_σ per spin with
E = −½c Σ_σ tr(P_σ K_σ)). The direct exchange is skipped under RI.
`validate_ri_jk_support` admits global hybrids and, until step 17, refused
range-separated functionals by name: the RI 2c/3c integrals were
Coulomb-kernel only.

| Case (B3LYP, 6-31G*, def2-universal-JKFIT, 150 × 590) | PySCF RI | exact | Planck |
|---|---|---|---|
| water RKS | −76.4009488436 | −76.4009350142 | every printed digit |
| water⁺ UKS | −75.9401245123 | −75.9401084943 | every printed digit |
| C1 H2O2 RKS | −151.5278433929 | −151.5278251054 | every printed digit |

Gated by `water_rks_b3lyp_rijk_631gd` (was `water_rks_b3lyp_rijk_rejected`),
`water_cation_uks_b3lyp_rijk_631gd`, `h2o2_rks_b3lyp_rijk_631gd` and the
marker `water_rks_hse06_rijk_rejected` (now `_gradient_rejected`, step 17).

### KS SOSCF and stability use the fitted operator (step 14)

`KsOrbitalHessianInputs` and `UksOrbitalHessianInputs`
(`src/dft/ks_orbital_hessian.h`) carry an optional `ri` Calculator pointer,
set at the four call sites under `scf_ri_jk`. With it, the J and K responses
come from `build_ri_j`/`build_ri_k` on a working-basis trial density, packed
with the working MOs (the RI builders work in the working basis), with the
direct path's prefactors (RKS J − ½c K under `kernel_scale`; UKS J − c K_σ).
The unpacked factors are built once per operator, not per product. The XC
kernel term stays on its Cartesian path. `validate_ri_jk_support` no longer
refuses SOSCF or stability.

| Case (6-31G*, def2-universal-JKFIT, 150 × 590) | PySCF on `density_fit()` | Planck | exact-integral Hessian |
|---|---|---|---|
| water RKS B3LYP, singlet (gen_g_hop_rhf/2) | +0.3242326 | +0.3242326 | +0.3242393 |
| water RKS B3LYP, triplet (rhf_external) | +0.2702975 | +0.2702975 | +0.2702970 |
| water⁺ UKS PBE (gen_g_hop_uhf) | +0.0688955 | +0.0688955 | +0.0689020 |

SOSCF reaches the RI DIIS energy with superlinear gradient decay (RKS
3.5e-3 → 2.3e-4 → 1.6e-5). Gated by
`{water_rks_b3lyp,water_cation_uks_pbe}_rijk_soscf_stability_631gd` (core) at
atol 2e-7, which the exact-integral Hessian fails on every eigenvalue (the
existing KS stability gates' 1e-6 would miss the triplet's 5e-7). The SOSCF
energy check cannot tell the two Hessians apart: both converge to the RI
minimum.

### KS RI-JK gradient, Cartesian (step 15)

Both KS gradients already had the Γ step 9's helper covers,
2 P_t⊗P_t − 2c (P_a·P_a + P_b·P_b). `compute_rks_gradient` reached it
through the closed-shell builder's RI branch with its exchange fraction since
step 9; `compute_uks_gradient` gets the same branch now. The XC terms and the
grid response are unchanged. `validate_ri_jk_support` admits gradient,
geomopt, frequency and geomopt+frequency workflows, and refuses them in a
spherical basis by name (step 16). (The DFT gradient debug breakdown still
splits Coulomb and exchange with exact integrals; it is a diagnostic print,
not part of the gradient.)

| Case (6-31G*, def2-universal-JKFIT, 150 × 590) | Reference | Planck |
|---|---|---|
| water RKS PBE gradient | PySCF DF analytic, grid response | ≤ 7e-11 Ha/Bohr, every component |
| C1 H2O2 RKS B3LYP gradient, 12 components | same | ≤ 7e-11 |
| water⁺ UKS B3LYP gradient | same | ≤ 7e-11 |
| water RKS PBE geomopt | PySCF geometric GAU_TIGHT, E_opt −76.3225206089 | identical |

PySCF's `geometric_solver.optimize(mf)` builds its own gradient object with
grid response off, so the reference passes the configured Gradients object
instead. Gated by `water_rks_pbe_rijk_gradient_631gd` (was
`water_rks_pbe_rijk_gradient_rejected`), `h2o2_rks_b3lyp_rijk_gradient_631gd`,
`water_cation_uks_b3lyp_rijk_gradient_631gd`, `water_rks_pbe_rijk_geomopt_631gd`
and the marker `water_rks_pbe_rijk_spherical_gradient_rejected`.

### Spherical RI gradients (step 16)

`build_ri_two_electron_gradient` now takes the three-index density in the
working space (working AO pairs × fitted aux) and lifts it before streaming:
each aux column is unpacked to the symmetric G_Q (the packed `w·γ3`,
halved off the diagonal, so pre-folded and single-ordering densities give the
same G), lifted Cᵀ G_Q C, and repacked with the Cartesian pair weight; the
aux index is multiplied by T_aux; and the metric charge becomes
T_auxᵀ γ_PQ T_aux. In a Cartesian run both lifts are skipped. The derivative
loops no longer refuse spherical bases, and `build_ri_scf_two_electron_gradient`
takes the stored working-basis densities (the gradient's P is the Cartesian
lift; in a Cartesian run they are the same matrix).

| Case (6-31G*, def2-universal-JKFIT, spherical) | Reference | Planck |
|---|---|---|
| water RHF gradient | PySCF DF analytic, `cart=False` (= its FD to 9.0e-11) | every printed digit |
| C1 H2O2⁺ UHF gradient, 12 components | same (= its FD to 9.7e-10) | every printed digit |
| water RKS PBE gradient (150 × 590) | PySCF DF analytic with grid response | ~1e-12 |

Gated by `water_rhf_rijk_spherical_gradient_631gd` (was
`water_rhf_rijk_spherical_gradient_rejected`),
`h2o2_cation_uhf_rijk_spherical_gradient_631gd` and
`water_rks_pbe_rijk_spherical_gradient_631gd` (was
`water_rks_pbe_rijk_spherical_gradient_rejected`). Doubling the off-diagonal
unpack factor fails both HF spherical cases and leaves the Cartesian ones
green.

**Spherical RI-MP2 was refused here, then enabled.** The lift serves it too
(its γ3 comes from the working-basis pair density), but its FD check failed
by 3.5e-6 (RMP2) / 1.6e-6 (UMP2), as did the same check in a Cartesian basis:
the RI-MP2 gradient itself was off. Once that was fixed
(`docs/RI_MP2_GRADIENT_RESPONSE.md`) the refusal was removed; the
spherical FD gates read 1.1e-7 / 1.5e-7.

### Range-separated RI-K, single points (step 17)

The RI 3c and 2c primitives take ω (`_3c_eri_primitive`,
`_2c_eri_primitive`). Under erf(ω r)/r every ρ in the recurrence becomes λρ
with λ = ω²/(ω² + ρ), the 1/(2δ) cross term included, and the seed gains √λ:
the same scaling `screened_kernel_data` applies in the 4-center engines. erfc
is Coulomb minus erf, per primitive (`kernel_primitive`). `compute_3c_eri` and
`compute_2c_eri` take `(kernel, ω)`, and `ensure_ri_pair_factors` fits each
attenuated kernel in its own attenuated metric (J_ω V_ω^{-1/2}), cached per
geometry next to the Coulomb factors.

The KS build splits exchange as PySCF does under density fitting (`dft/rks.py`
`get_veff`, `DF.range_coulomb`). With Planck's K = c_fr K[1/r] + c_sr K[erfc]:

| Functional class | Fitted terms |
|---|---|
| global hybrid (c_sr = 0) | c_fr K[1/r] |
| erfc only (c_fr = 0, HSE) | c_sr K[erfc] |
| erf only (c_fr + c_sr = 0, LC) | c_fr K[erf] |
| both (CAM, ωB97X) | (c_fr + c_sr) K[1/r] − c_sr K[erf] |

Every row is the same operator as the exact path, but each fit differs, so
the split decides the RI energy.

Integrals: `planck-ri-3c-eri` now also compares the erf and erfc 3c tensors
and metrics with PySCF's (`mol.omega = ±0.4`, cc-pVDZ / cc-pVDZ-RIFIT):
≤ 2.6e-13 and ≤ 5.7e-13. Dropping λ from the 1/(2δ) term fails it by 0.53.

| Case (6-31G*, def2-universal-JKFIT, 150 × 590) | PySCF RI | Planck − PySCF |
|---|---|---|
| water RKS HSE06 (erfc) | −76.3251853573 | 1.3e-10 |
| water RKS CAM-B3LYP (1/r + erf) | −76.3726981874 | 2e-11 |
| water RKS ωB97 (erf) | −76.3858472664 | 2.3e-9 |
| water⁺ UKS CAM-B3LYP | −75.9119215357 | 2.5e-11 |

The HSE06 gap is the functional: Planck's exact-integral energy is the same
1.2e-10 from PySCF's (libxc 7.0.0 against 7.1.2). The ωB97 gap is the fit:
its erf metric is near-singular (both codes drop modes below 1e-7 and keep
one at 1.1e-7), which amplifies the 1e-13 integral differences; at lindep
1e-6 in both codes it is 4.2e-9. Gated by `water_rks_{hse06,camb3lyp,wb97}_rijk_631gd`
and `water_cation_uks_camb3lyp_rijk_631gd`, ωB97 at 5e-9.

**Found on the way: exact-path LC functionals had no exact exchange.** The KS
build guarded exact exchange on c_fr + c_sr, which is 0 for a pure
long-range-corrected functional (ωB97, LC-ωPBE: c_fr = 1, c_sr = −1) whose
exchange K[1/r] − K[erfc] = K[erf] is not. Water/6-31G* ωB97 came out at
−74.3401040601 instead of PySCF's −76.3858233593. Now each coefficient is
tested; `water_rks_wb97_631gd` gates it (Planck −76.3858233593). No earlier
case used a functional with c_sr = −c_fr.

Gradients, SOSCF and stability followed in step 18.

### Range-separated RI-K: gradients, geomopt, SOSCF, stability (step 18)

One term split serves every consumer: `RI::ri_exchange_terms(c_fr, c_sr, ω)`
returns the table above as `{kernel, coefficient, ω}` terms, and the Fock
build, the gradient and the KS orbital Hessian all read it, so they cannot
disagree on which fits exist.

- **Derivative integrals.** `compute_3c_deriv_elem` and
  `compute_2c_deriv_elem` take `(kernel, ω)` and route each primitive through
  `kernel_primitive`, the same erf / Coulomb − erf choice the energy
  integrals use. The 2ζ·raise − l·lower identity is kernel-independent (the
  kernel depends on r12 only), so nothing else changes.
- **Gradient.** Each fit contributes the step-9 contraction with its own
  X_t = J_t V_t⁻¹ and its own dJ_t, dV_t:
  `build_ri_scf_two_electron_gradient(Pa, Pb, terms)` runs the Coulomb fit
  (J plus any Coulomb exchange term), then one pass per attenuated term with
  exchange only. X comes from the cached factors, X = B L⁻¹ (Cholesky) or
  B T (pruned eigen), so the attenuated cache now keeps its metric
  (`AttenuatedRIFactors::metric`). Under RI the KS gradient skips the exact
  long-range correction, which the fits already carry.
- **Orbital Hessian.** `RiResponse` holds one unpacked factor set per term
  and returns Σ_t c_t K_t(D); SOSCF, stability and CPKS take it unchanged.
- **Geometry.** `ri_invalidate_if_geometry_moved` already cleared the
  attenuated fits, so geomopt and frequencies rebuild them per geometry.

Gates (6-31G*, def2-universal-JKFIT, 150 × 590, against
`tests/pyscf/ri_jk_dft_references.py`):

| Case | Planck − PySCF |
|---|---|
| water RKS HSE06 gradient (erfc) | ≤ 3e-11 Ha/Bohr |
| C1 H2O2 RKS CAM-B3LYP gradient (1/r + erf) | ≤ 3.0e-9 |
| water⁺ UKS CAM-B3LYP gradient | ≤ 1.2e-9 |
| water RKS HSE06 geomopt, E_opt | 1e-10 Eh |
| water RKS CAM-B3LYP stability (singlet, triplet) | every printed digit |
| water⁺ UKS HSE06 stability | every printed digit |

**The erf gap is PySCF's.** The CAM gradients through the exact integrals
agree to 1e-10 between the codes, so the 3e-9 is in the erf fit. A
Richardson FD of Planck's RI energy (C1 H2O2, h = 5e-4 and 1e-3 Å) gives
−0.0317493877 / −0.0241474445 for atom 1 x / atom 2 z; Planck's analytic
values are −0.0317493873 / −0.0241474446 (≤ 4e-10), PySCF's −0.0317493843 /
−0.0241474419. The erf metric is ill-conditioned (the ωB97 energy note
above), which amplifies the two codes' differing treatment of it in the
gradient. The CAM gates use atol 5e-9. The same conditioning moves the C1
H2O2 CAM energy 1.6e-9 from PySCF (the exact-integral energies agree to
every printed digit), so that case's energy atol is 5e-9 too.

Not added: an ωB97 (erf-only) gradient gate. Its metric is the near-singular
one; CAM exercises the same erf derivative path.

## Not done

Nothing in this scope. A separate `scf_ri_basis` keyword was decided against
(step 1): RI-JK and RI-MP2 share one fitting cache.

## Out of scope

Each is a new capability, not a gap in routine RI-JK, and is tracked in
`vault/Status/Open Work.md`:

- **RI double hybrids (RI-DH, O9)**: the RI-JK half and the streamed
  derivative contraction it needs are in place.
- **Full-symmetry RI-JK** (symmetry-orbit folding) and COSX/seminumerical
  exchange.
- **The rest of the speed work** in `docs/ERI_FOCK_BLAS_SCOPE.md` (B1 BLAS,
  B2 RI-K from C_occ). The RI 3c/2c kernels are done
  (`docs/RI_KERNEL_PERFORMANCE.md`).
