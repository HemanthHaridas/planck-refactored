# How does the analytic RHF Hessian work under RI-JK?

Scope, open only for its docs step. Piece B of `docs/FREQUENCY_CLOSURE_SCOPE.md`
(Open Work item 7). Builds on `docs/ANALYTIC_HESSIAN.md` (the exact-integral
Hessian) and `docs/RI_JK_ROUTINE.md` (the RI-JK energy, gradient and
frequencies).

**RHF frequencies under `scf_ri_jk` now run on the analytic Hessian**, with
IR and static Raman, under `hessian analytic` or the default `hessian auto`.
The Hessian equals PySCF `df.hessian.rhf` element by element to ≤ 3.2e-9
Ha/Bohr², and that gap is PySCF's (see Evidence). Basis sets beyond the
second-derivative kernel's angular momentum are refused by name.

## Answer

**Three exact-integral calls in `src/freq/analytic_hessian.cpp` get fitted
twins. Everything else carries over unchanged.**

| Exact call | Fitted twin (`src/post_hf/ri/ri_eri.cpp`) | Used for |
|---|---|---|
| `_compute_eri_hessian(P)` | `build_ri_scf_two_electron_hessian(calc, P)` | explicit 2e Hessian |
| `_compute_derivative_fock(P)` | `build_ri_derivative_fock(calc, {P})` | F^x in `solve_nuclear_response` |
| `_compute_derivative_fock({P^a})` | the same, three densities | static Raman (`property_derivatives`) |

`analytic_hessian.cpp` reaches them through two helpers, `derivative_fock`
and `eri_hessian`, which pick exact or fitted on `calc._scf._ri_jk`.

`analytic_hessian_refusal` has two RI-JK conditions:
- it needs the RI cache primed at the current geometry;
- it needs orbital L ≤ 5 and aux L ≤ 10, the second-derivative kernel's
  limit (L_μ + L_ν + 2 and L_P + 2 ≤ `hgp_block::kMaxL` = 12).

Each failure is refused with a message naming it.

These are already fitted under `scf_ri_jk`, so they need no change:
- `SCF::fock_batch`, which builds each channel from the fitted J and K
  (`src/scf/scf.cpp`);
- `OrbitalHessian::rhf`, which goes through `fock_batch`;
- everything built on those two: the CPHF, the oo-block term, G(dP) in the
  assembly, the field responses and the 2n+1 Raman terms.

The new integral work underneath is two passes:
- **Second-derivative loops** over the 3c and 2c integrals
  (`for_each_3c_deriv2`, `for_each_2c_deriv2`), on `HgpDeriv2BlockKernel`.
- **The ip1 block pass** (`for_each_3c_ip1_block`). Both the fit-response
  term and F^x are built from it.

## The math

Notation:
- J_P = (μν|P), the 3c integrals.
- V = (P|Q), the 2c metric.
- For a density d: ρ[d]_P = Σ d_μν (μν|P) and c[d] = V⁻¹ ρ[d].

At fixed P, the RHF two-electron energy is a sum of fitted self-energies:

    E2 = Σ_t w_t E[d_t],   E[d] = ½ ρ[d]ᵀ V⁻¹ ρ[d]

With P = U s Uᵀ, the terms are:
- **Coulomb:** d = P, with w = 1.
- **Exchange:** d = u_k u_lᵀ for every pair k, l, with w = −½ s_k s_l.
  For RHF, s = 2 and w = −2, which gives −Σ_ij (ij|ij)_fit.

Each E[d] has the same first and second derivatives:

    ∂_x E    = c·ρ^x − ½ c·V^x·c
    ∂_x∂_y E = [c·ρ^xy − ½ c·V^xy·c]  +  r^xᵀ V⁻¹ r^y,
    r^x = ρ^x − V^x c   (ρ^x = J^xᵀ d, ρ^xy = J^xyᵀ d)

(∂_y c = V⁻¹ r^y; the two c^y terms combine into the last product.)

The **frozen-fit term** is the bracket. It is the RI gradient's 2e
contraction with second-derivative integrals in place of first-derivative
ones:
- Summed over t, the 3c contraction is the gradient's three-index density.
  For RHF that is Γ_(μν),Q = P_μν c_Q − ½ (P X_Q P)_μν, with X = J V⁻¹.
- The 2c contraction is its metric charge γ_PQ.

The **fit-response term** is H_resp(x, y) = Σ_t w_t r_t^xᵀ V⁻¹ r_t^y: a Gram
matrix over 3N vectors in the fitted metric.

The **fitted derivative Fock** at fixed symmetric D, with Y_P = Σ_Q V⁻¹_PQ J_Q:

    J^x[D] = Σ_P (∂_x J_P) c_P[D] + Σ_P Y_P r^x_P[D]
    K^x[D] = Σ_P (∂_x J_P D Y_P + Y_P D ∂_x J_P) − Σ_PQ V^x_PQ Y_P D Y_Q
    G^x[D] = J^x − ½ K^x

K^x never uses the symmetry of D, so piece C's antisymmetric exchange-only
channel under RI can come from the same code.

**Spherical aux.** The fitted aux is T times the Cartesian aux (T =
`cart_to_sph`; identity for a Cartesian fit). Every formula holds on the
Cartesian aux with V⁻¹ replaced by M = Tᵀ V⁻¹ T. So r is built on the
Cartesian aux and taken to the fitted space as r Tᵀ, and Ỹ = J M.

## The ip1 block

ip1^q_P(μ, ν) = ∂/∂μ_q (μν|P): the derivative on the bra function only, as a
full nb × nb Cartesian matrix (PySCF's `int3c2e_ip1`). For x = (atom a, q):

    ∂_x (μν|P) = [μ on a] ip1(μ,ν) + [ν on a] ip1(ν,μ)     orbital legs
               − [P on a] (ip1(μ,ν) + ip1(ν,μ))           aux leg

The aux leg follows from translational invariance: the unit partner function
has exponent 0 (`ri_block.h`). Every consumer then becomes a matrix product
on the block, not a per-element scatter.

`fill_ip1_block` fills it from the kernel's A leg at (μ, ν) and its B leg at
(ν, μ). It shares one per-aux-shell visitor (`visit_3c_deriv_shell`) with the
first-derivative loop, so both read identical kernel output. Layout:
`ip1[3 cc + q]` for aux function `offsets[K] + cc`.

## How each piece is built

### Second-derivative loops

- **Kernel and limits:** `HgpDeriv2BlockKernel` on the existing
  `block::Layout::request_3c` / `request_2c` requests, Coulomb only.
- **No per-element fallback.** A block the kernel declines is an error; it
  needs L_A + L_B + 2 and L_aux + 2 ≤ `hgp_block::kMaxL` = 12.
  `analytic_hessian_refusal` checks this before the run and refuses by name.
- **Threading and MPI:** threaded over aux shells, MPI-striped.
- **Legs:** Cartesian on every leg; callers lift the aux index.

### Explicit RI Hessian

`build_ri_scf_two_electron_hessian(calc, P)`, with P the total density in the
working basis. It is the sum of two terms.

**Frozen-fit term.** The gradient and the Hessian contract the identical
density through two shared helpers:
- `build_scf_gamma3` builds Γ.
- `lift_ri_contraction` does the spherical and aux lift.

The only difference is the derivative order of the loop they feed.

**Fit-response term.**
- P = U s Uᵀ is factored in the working basis (`symmetric_low_rank`) and
  lifted to Cartesian as Cᵀ U.
- The fitted charges c_kl,Q = u_kᵀ X[Q] u_l are taken in the working basis
  and lifted as c T.
- T^q_P = ip1^q_P U is held whole.
- r^x_kl streams over k. The ρ^x part is a per-atom row sum of U and T.
- V^x c uses the three P-leg metric derivatives
  D^q(P, Q) = ∂/∂P_q (P|Q) (`metric_leg_derivative`), since
  V^x_PQ = [P on a] D^q(P,Q) + [Q on a] D^q(Q,P). That is 3 naux² instead
  of 3N full dV matrices.
- The Gram is formed as S = r Tᵀ L^{-T} (`apply_metric_to_rows`), then
  H += w S Sᵀ.
- The Coulomb residual is Σ_k s_k r_kk.

**Parallel layout.** k is striped over MPI ranks, and V^x c and the Gram are
threaded. The Gram partials are summed in fixed l order, so H is bitwise
equal at any thread count.

### Fitted derivative Fock

`build_ri_derivative_fock(calc, densities)`. It takes Cartesian densities and
returns Cartesian G^x at index x · nd + m, the layout and interface of the
multi-density `_compute_derivative_fock`. The caller lifts the density in
and takes G^x to the working basis, as on the exact path.

**Cartesian fit.** Ỹ = J M is built from the Cartesian-AO 3c tensor
(`compute_3c_eri_cartesian`, also the first stage of `compute_3c_eri`). The
working-basis cache cannot serve: the spherical K needs J on Cartesian AO
legs.

**Pass over ip1 blocks.** With W_P = D Ỹ_P, it accumulates, per density and
direction:

    A = Σ_P c̃_P ip1_P              B_a = Σ_{P on a} c̃_P ip1_P
    E = Σ_P ip1_P W_P              G_a = Σ_P ip1_Pᵀ R_a W_P
    H_a = Σ_{P on a} (ip1_P + ip1_Pᵀ) W_P

so that:

    Σ_P c̃_P ∂J_P = R_a A + (R_a A)ᵀ − (B_a + B_aᵀ)
    Σ_P ∂J_P W_P  = R_a E + G_a − H_a

R_a keeps atom a's rows. ρ^x is a per-atom row sum of D ∘ ip1.

**The remaining terms:**
- J's Y r^x term is one GEMM, Ỹ r.
- K's V^x term is N + Nᵀ, with N = Σ_{P on a} Ỹ_P D Z^q_P and
  Z^q = Ỹ D^qᵀ.

**Determinism and MPI.** Aux shells go to fixed bins summed in bin order, as
in `_compute_derivative_fock`, so the result is the same at any thread
count. Aux shells are striped over ranks, and G is summed over ranks.

**Symmetric densities only.** The K^x assembly (M + Mᵀ) assumes D = Dᵀ, so
a non-symmetric density is refused rather than returned silently wrong.

## Evidence

### Whole frequency runs

Regression cases in `tests/regression_cases.json`, all spherical 6-31G* /
def2-universal-JKFIT unless noted:

| Case | Against | Result |
|---|---|---|
| `water_rhf_rijk_analytic_hessian_631gd` | PySCF `df.hessian.rhf`, every element | 2.4e-10 (atol 5e-9) |
| `h2o2_rhf_rijk_analytic_hessian_631gd` (C1, `raman`) | the same | 3.2e-9 (atol 5e-9); see below |
| the same | semi-numerical run of the same input | IR 9.9e-4 km/mol, Raman 6.1e-4 Å⁴/amu, frequencies 0.069 cm⁻¹ |
| the same | its own two routes | dipole derivatives (nuclear vs field) 4.6e-10; ∂α_ab = ∂α_ba to 5.4e-11 |
| `water_rhf_rijk_analytic_hessian_631gd_symm` (C2v, response for 2 of 3 atoms) | the symmetry-off run | frequencies to 3e-11 cm⁻¹ |
| `water_rhf_rijk_analytic_freq_631gd` (Cartesian) | `water_rhf_rijk_freq_631gd`, now pinned to `hessian numerical` | 0.09 cm⁻¹, the semi-numerical step error |
| `h2o2_rhf_rijk_analytic_hessian_mpi_smoke` | serial, 2 and 3 ranks | printed frequencies and ZPE equal at atol 0; Hessian elements to 1.9e-12 |

**The H2O2 gap is PySCF's.** Planck's RI Hessian is 3.2e-9 from PySCF's on
H2O2, against 5.3e-10 for the exact path on the same molecule. The evidence
that it is on PySCF's side:
- PySCF's Hessian breaks translational invariance by 3.4e-9; Planck's
  holds to 5e-11.
- The gap is concentrated in the atom-1 self block, where an invariance
  defect lands.
- PySCF's matrix is asymmetric by 5e-10; Planck's is exactly symmetric.
- Converging Planck's SCF to 1e-13 instead of 1e-11 moves no element by
  more than 3e-12.

**MPI rounding.** The fitted path has more rank reductions than the exact
one (bins, Gram, metric solves), so MPI agrees with serial to 1.9e-12
rather than the exact path's 3.5e-14.

**No Cartesian JKFIT PySCF gate.** Its metric has cond 8e11
(`RI_JK_ROUTINE.md` step 9), and PySCF mixes Cholesky with `_pinv` on it.
The Cartesian case is gated against Planck's own semi-numerical Hessian
instead.

**Reference script.** `tests/pyscf/analytic_hessian_references.py` uses
`mf.density_fit` when the input sets `scf_ri_jk`. On density-fitted water
at conv_tol 1e-13, PySCF's 8-vector DIIS breaks its `eigh`; the script then
retries with a 6-vector space. That leaves the existing exact-path
references unchanged.

### Unit-level gates

Each piece is gated against a five-point FD (h = 1e-3 Bohr) of the quantity
it differentiates, on every element.

| Piece | Gate | Fixture | Worst error / max element |
|---|---|---|---|
| 3c second derivatives | `planck-ri-derivative2-fd`, vs FD of `compute_3c_eri_deriv` | C1 water, cc-pVDZ, cc-pVDZ-RIFIT / def2-universal-JKFIT | 1.9e-11 / 4.8; 2.9e-11 / 5.5 |
| 2c second derivatives | the same, vs FD of `compute_2c_eri_deriv` | the same | 6.1e-11 / 3.1; 7.0e-11 / 4.9 |
| ip1 block pass | the same, `compute_3c_eri_deriv_from_ip1` vs `compute_3c_eri_deriv` | the same | 1.2e-14 / 2.5; 1.3e-14 / 3.1 |
| Explicit RI Hessian | `planck-ri-jk-hessian-fd`, vs FD of `build_ri_scf_two_electron_gradient` at fixed P | C1 H2O2, random rank-9 P; Cartesian cc-pVDZ / cc-pVDZ-RIFIT, spherical 6-31G* / def2-universal-JKFIT | 2.4e-10 / 9.2; 4.6e-11 / 8.8 |
| Fitted derivative Fock | the same test, vs FD of `build_ri_fock_rhf` at fixed D | the same, for that P and a full-rank random symmetric D, in one two-density call | 4.3e-11 / 4.4; 3.6e-11 / 3.3 |

Other unit-level checks:

- **Second derivatives:** translational residual ≤ 2e-12, x ↔ y asymmetry
  ≤ 1e-15.
- **Output symmetry:** max |H − Hᵀ| ≤ 4.6e-15 and max |G^x − G^xᵀ| ≤ 8.9e-16.
- **Derivative Fock, piece by piece.** Its J^x and K^x halves each match
  the FD of `build_ri_j` and `build_ri_k` alone (≤ 4e-11 and ≤ 2e-11). A
  two-density call equals two one-density calls to 2e-14.
- **The response-term gate tests something.** With the fit-response term
  removed, the Hessian error is 0.75 (Cartesian) and 0.59 (spherical).
- **No regression.** After the refactors, the 19 RI-JK gradient, geomopt
  and frequency regression cases pass, including the MPI smoke case.

Why the gates use these fixtures:
- **C1, not water's C2v.** Water's C2v has too few independent components to
  tell the terms apart.
- **A random P.** The fixed-P identities hold for any symmetric density, so
  no SCF is needed and every exchange pair is exercised.

### Cost of one explicit-Hessian call

C1 cyclohexane, 6-31G* spherical / def2-universal-JKFIT (nb 108,
naux 774 Cartesian, rank 24):

| Phase | 8 threads | 1 thread |
|---|---|---|
| frozen-fit 3c (second-derivative pass) | 2.11 s | 11.58 s |
| frozen-fit 2c | 0.23 | 1.25 |
| T = ip1 · U | 0.21 | 1.08 |
| k stream (ρ^x, V^x c, Gram) | 0.28 | 0.75 |
| total | 2.86 | 14.78 |

- **Why k is striped.** With k unthreaded and repeated on every rank, the k
  stream was 0.40 s of 2.93 s at 8 threads. It would not shrink with ranks:
  about 28 % at 2 ranks × 4 threads. That is why it is striped over ranks
  and threaded.
- **The remaining lever** is the frozen 3c pass, at 74 %: the deferred 3c
  screening (K2 in `RI_KERNEL_PERFORMANCE.md`).

## Memory

Held at once, beyond the exact Hessian's O(N · nb²) matrices:

| Object | Size | Water / 6-31G* | 40 atoms, nb 400, r 40, naux 1500 |
|---|---|---|---|
| T^q_P = ip1^q_P U (explicit Hessian) | 3 · naux · nb · r | small | 0.58 GB |
| r^x_kl for one k | 3N · r · naux | small | 58 MB |
| D^q (both) | 3 · naux² | small | 54 MB |
| Ỹ, packed (derivative Fock) | naux · nb²/2 | small | 0.96 GB |
| derivative-Fock bins | ≤ 256 MB total, ≤ 64 bins | — | — |

Two shortcuts, each marked in the code with a `ponytail:` comment:
- **T is held whole.** Past the budget, the ip1 pass can be recomputed per
  k block (one 3c pass each).
- **The derivative Fock forms W_P = D Ỹ_P densely**, nb³ per aux function
  and density. A low-rank D = U s Uᵀ (P and the field densities) cuts that
  to nb² r.

The 30–40-atom run in piece D decides whether either is needed.

## What is left

**Docs.**
- Rename this file to `RI_JK_HESSIAN.md`, keeping it as the answer.
- Update `ANALYTIC_HESSIAN.md`: RI-JK moves from the fall-back list to the
  supported set.
- Update `FREQUENCY_CLOSURE_SCOPE.md`: piece B is done.
- Update `vault/Status`.

## Not in this scope

- **Range-separated fits** (attenuated kernels; `HgpDeriv2BlockKernel` is
  Coulomb only). They belong to the KS Hessian, Open Work item 12.
- **UHF and ROHF under RI:** item 12, and item 6 for ROHF.
- **Dynamic-α Raman:** piece C. It gets its RI form from K^x once C lands on
  the exact path.
- **3c screening** for the second-derivative pass: the RI kernel work's
  deferred K2 (`RI_KERNEL_PERFORMANCE.md`).
