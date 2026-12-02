# How does the analytic RHF Hessian work under RI-JK?

Scope, open: steps 1–3 of 6 done. Piece B of `docs/FREQUENCY_CLOSURE_SCOPE.md`
(Open Work item 7). Builds on `docs/ANALYTIC_HESSIAN.md` (the exact-integral
Hessian) and `docs/RI_JK_ROUTINE.md` (the RI-JK energy, gradient and
frequencies).

## Where it stands (2026-12-02)

**The explicit RI Hessian exists and is FD-gated. Next is step 4, the
fitted derivative Fock.**

| Piece | Entry (`src/post_hf/ri/ri_eri.cpp`) | Gate |
|---|---|---|
| 3c second derivatives | `for_each_3c_deriv2`, oracle `compute_3c_eri_deriv2` | vs five-point FD of the first derivative: ≤ 2.9e-11 (max element 5.5) |
| 2c second derivatives | `for_each_2c_deriv2`, oracle `compute_2c_eri_deriv2` | the same: ≤ 7.0e-11 (max element 4.9) |
| ip1 block pass | `for_each_3c_ip1_block`, oracle `compute_3c_eri_deriv_from_ip1` | vs `compute_3c_eri_deriv`: ≤ 1.3e-14 (max element 3.1) |
| Explicit RI Hessian | `build_ri_scf_two_electron_hessian(calc, P)` | vs five-point FD of the RI-JK gradient on C1 H2O2: ≤ 2.4e-10 (max element 9.2) |

The first three gates (`planck-ri-derivative2-fd`) run on C1 water /
cc-pVDZ with both aux sets (cc-pVDZ-RIFIT and def2-universal-JKFIT). The
Hessian gate is `planck-ri-jk-hessian-fd`, Cartesian and spherical. One
per-aux-shell visitor (`visit_3c_deriv_shell`) feeds both the
first-derivative loop and the ip1 pass. The gradient and the Hessian share
their Γ and their lift.

Still open: the fitted derivative Fock (step 4), wiring and PySCF gates
(step 5), docs (step 6). Nothing
user-facing has changed yet: `scf_ri_jk` with `hessian analytic` is still
refused.

## Answer so far

**Three exact-integral calls in `src/freq/analytic_hessian.cpp` get fitted
twins. Everything else carries over unchanged.**

| Exact call today | Fitted twin | Where it is used |
|---|---|---|
| `_compute_eri_hessian(P)` | explicit RI Hessian: frozen-fit term + fit-response term | `analytic_rhf_hessian` |
| `_compute_derivative_fock(P)` | `build_ri_derivative_fock({P})` | F^x in `solve_nuclear_response` |
| `_compute_derivative_fock({P^a})` | the same, three densities | static Raman, `property_derivatives` |

Already fitted under `scf_ri_jk`, so no change is needed in:
- `SCF::fock_batch`, which builds each channel from the fitted J and K
  (`src/scf/scf.cpp`);
- `OrbitalHessian::rhf`, which goes through `fock_batch`;
- everything built on those two: the CPHF, the oo-block term, G(dP) in the
  assembly, the field responses and the 2n+1 Raman terms.

**What is new:**
- second-derivative loops over the 3c and 2c integrals, on the existing
  `HgpDeriv2BlockKernel`;
- one first-derivative "ip1 block" pass that the fit-response term and
  F^x are both built from.

## The math

Notation:
- J_P = (μν|P), the 3c integrals.
- V = (P|Q), the 2c metric.
- For a density d: ρ[d]_P = Σ d_μν (μν|P) and c[d] = V⁻¹ ρ[d].

At fixed P, the RHF two-electron energy is a sum of fitted self-energies,
one per term t:

    E2 = Σ_t w_t E[d_t],   E[d] = ½ ρ[d]ᵀ V⁻¹ ρ[d]

The terms are:
- **Coulomb:** d = P, with w = 1.
- **Exchange:** one term per occupied pair ij, with d = φ_i φ_jᵀ
  (symmetrized) and w = −2. This is −Σ_ij (ij|ij)_fit.

Each E[d] has the same first and second derivatives:

    ∂_x E    = c·ρ^x − ½ c·V^x·c
    ∂_x∂_y E = [c·ρ^xy − ½ c·V^xy·c]  +  r^xᵀ V⁻¹ r^y,
    r^x = ρ^x − V^x c   (ρ^x = J^xᵀ d, ρ^xy = J^xyᵀ d)

(∂_y c = V⁻¹ r^y; the two c^y terms combine into the last product.)

**Frozen-fit term (bracket).** This is the RI gradient's 2e contraction
with second-derivative integrals in place of first-derivative ones.
- Summed over t with weights w_t, the 3c contraction gives the RI
  gradient's own three-index density. For RHF that is
  Γ_(μν),Q = P_μν c_Q − ½ (P X_Q P)_μν, with X = J V⁻¹.
- The 2c contraction gives its metric charge γ_PQ.
- `build_ri_scf_two_electron_gradient` already builds both. So the frozen
  term is `build_ri_two_electron_gradient` with (3c)'' and (2c)''
  integrals, fed the same Γ and γ.

**Fit-response term.** H_resp(x, y) = Σ_t w_t r_t^xᵀ V⁻¹ r_t^y: a Gram
matrix over 3N vectors in the fitted metric. It is built as s = L⁻¹ r with
the existing metric factor, then one GEMM.
- **Coulomb:** r^x is 3N × naux. Trivial size.
- **Exchange:** r_ij^x is 3N × nocc² × naux. This is the memory risk (see
  Memory).

**Fitted derivative Fock** at fixed symmetric D, with Y_P = Σ_Q V⁻¹_PQ J_Q:

    J^x[D] = Σ_P (∂_x J_P) c_P[D] + Σ_P Y_P r^x_P[D]
    K^x[D] = Σ_P (J^x_P D Y_P + Y_P D J^x_P) − Σ_PQ V^x_PQ Y_P D Y_Q
    G^x[D] = J^x − ½ K^x

K^x never uses the symmetry of D. So the antisymmetric exchange-only channel
that piece C needs under RI comes from the same code.

## The ip1 block: the one shared first-derivative pass

For each aux function P and direction q, define ip1^q_P(μ, ν) = ∂/∂μ_q (μν|P):
the derivative on the bra function μ, as a full nb × nb Cartesian matrix.
This is PySCF's `int3c2e_ip1`.

- **Orbital legs.** Rows of ip1 split cleanly by atom. For x = (a, q), the
  orbital-leg part of ∂_x J_P is R_a ip1^q_P plus its transpose, where R_a
  keeps the rows on atom a.
- **Aux leg.** By translational invariance (the unit function's derivative
  vanishes, `ri_block.h`), the aux-leg part for the atom carrying P is
  −(ip1^q_P + ip1^q_Pᵀ).

Every consumer is then a GEMM on this block, never a per-element scatter:
- ρ^x[d] for the Coulomb term and for every occupied pair. The pair form
  goes through T^q_P = ip1^q_P C_o, PySCF's `rhok_ip1`.
- Σ_P ∂_x J_P c_P and the J_P^x D Y_P products of K^x.

**Source:** the existing `HgpDerivBlockKernel` already returns the A, B and
C legs separately (`for_each_3c_deriv`). The ip1 pass fills ip1 from the A
leg, and from the B leg transposed, per aux shell. Each thread holds
3 · nb² · (functions in the shell).

**2c side:** V^x c needs only ∂_P(P|Q), from `for_each_2c_deriv`.

## Steps

1. **RI second-derivative loops.** `for_each_3c_deriv2` and
   `for_each_2c_deriv2` run `HgpDeriv2BlockKernel` on the existing
   `block::Layout::request_3c` / `request_2c` requests.
   - **No per-element fallback.** A block the kernel declines is a refusal,
     named in `analytic_hessian_refusal` by L. The kernel needs
     L_A + L_B + 2 and L_aux + 2 ≤ `hgp_block::kMaxL` = 12.
   - **Threading and MPI:** threaded over aux shells, MPI-striped like the
     first-derivative loops.
   - **Gate:** each block against a five-point FD of the first-derivative
     loop, every leg pair (AA, AB, AC, BB, BC, CC; 2c: PP, PQ). The loops
     are Cartesian on every leg; callers lift the aux index, as the gradient
     does.
   - **Done 2026-12-02.** `for_each_3c_deriv2` and `for_each_2c_deriv2`,
     with the oracles `compute_3c_eri_deriv2` / `compute_2c_eri_deriv2`,
     gated by `planck-ri-derivative2-fd`. The fixture is C1-distorted water,
     cc-pVDZ, h = 1e-3 Bohr, checked on every element of every (x, y)
     block:

     | Aux set | 3c worst / max element | 2c worst / max element |
     |---|---|---|
     | cc-pVDZ-RIFIT | 1.9e-11 / 4.8 | 6.1e-11 / 3.1 |
     | def2-universal-JKFIT | 2.9e-11 / 5.5 | 7.0e-11 / 4.9 |

     Translational residual ≤ 2e-12, x ↔ y asymmetry ≤ 1e-15.
2. **The ip1 block pass.** `for_each_3c_ip1_block(calc, stripe, fn)`.
   - **Gate:** scattered to atoms, it equals `compute_3c_eri_deriv`
     exactly.
   - **Done 2026-12-02.** `for_each_3c_ip1_block` and the first-derivative
     loop share one per-aux-shell visitor (`visit_3c_deriv_shell`), so they
     read the same kernel output. Block layout: `ip1[3 cc + q]` for aux
     function `offsets[K] + cc`. The oracle `compute_3c_eri_deriv_from_ip1`
     rebuilds the first derivative from it, with the aux leg taken by
     translational invariance. `planck-ri-derivative2-fd` checks the oracle
     on the same fixture: it differs by ≤ 1.3e-14 (elements up to 3.1) with
     both aux sets.
3. **Explicit RI Hessian.** `build_ri_scf_two_electron_hessian(calc, P)` =
   frozen-fit term + fit-response term.
   - **Shared Γ.** Factor the Γ/γ builder out of
     `build_ri_scf_two_electron_gradient`, so the gradient and the Hessian
     contract the identical density.
   - **Shared skin.** Share the spherical/aux lift in
     `build_ri_two_electron_gradient` the same way. One parameter picks the
     kernel order (first or second derivative); no parallel copy.
   - **Gate:** against FD of `build_ri_scf_two_electron_gradient` at fixed
     P, with the RI caches rebuilt at each displaced geometry. Use C1 H2O2:
     water's C2v has too few independent components to tell terms apart.
   - **Done 2026-12-02.** `build_ri_scf_two_electron_hessian(calc, P)`.
     - The gradient and the frozen-fit term share `build_scf_gamma3` (Γ)
       and `lift_ri_contraction` (the spherical and aux lift). Only the
       derivative order of the loop they feed differs.
     - Fit response:
       - P = U s Uᵀ is factored in the working basis and lifted as Cᵀ U.
       - T = ip1 · U is held whole, and r^x streams over k.
       - V^x c uses the three P-leg metric derivatives D^q (3 · naux²), not
         3N full dV matrices.
     - Gated by `planck-ri-jk-hessian-fd` against a five-point FD
       (h = 1e-3) of the RI-JK gradient on C1 H2O2, with a fixed random
       rank-9 P:

       | Basis / aux | worst \|H − FD\| / max element | max \|H − Hᵀ\| |
       |---|---|---|
       | cc-pVDZ / cc-pVDZ-RIFIT (Cartesian) | 2.4e-10 / 9.2 | 4.6e-15 |
       | 6-31G* / def2-universal-JKFIT (spherical) | 4.6e-11 / 8.8 | 4.4e-15 |

       The gate catches a dropped response term: without it the error is
       0.75 and 0.59.
     - **Profile.** One call on C1 cyclohexane, 6-31G* spherical /
       def2-universal-JKFIT (nb 108, naux 774 Cartesian, rank 24):

       | Phase | 8 threads | 1 thread |
       |---|---|---|
       | frozen-fit 3c (second-derivative pass) | 2.11 s | 11.58 s |
       | frozen-fit 2c | 0.23 | 1.25 |
       | T = ip1 · U | 0.21 | 1.08 |
       | k stream (ρ^x, V^x c, Gram) | 0.28 | 0.75 |
       | total | 2.86 | 14.78 |

       Before the fix, the k stream took 0.40 s of 2.93 s at 8 threads, and
       every MPI rank repeated it. It is now striped over ranks, with
       V^x c and the Gram threaded. The Gram partials are summed in fixed
       order, so H is bitwise equal at 1 and 8 threads. The frozen 3c pass is
       the remaining lever, at 74 %; that is the deferred 3c screening (K2).
4. **Fitted derivative Fock.** `build_ri_derivative_fock(calc, densities)`,
   with the same output layout as the multi-density
   `_compute_derivative_fock`: x · nd + m, Cartesian AOs.
   - **Gate:** against FD of `build_ri_fock_rhf(D)` at fixed D, for the SCF
     P and for a random symmetric D. C1.
5. **Wire it in.** In `analytic_hessian.cpp`, one helper per call site picks
   exact or fitted on `calc._scf._ri_jk`. Drop the "RI-JK is not
   implemented" refusal and add the L refusal from step 1.
   - **Reference:** PySCF `df.hessian.rhf`, defaults kept
     (`auxbasis_response = 2`), every element. Use Planck's GBS for the
     basis and the aux set, CODATA 2018 Bohr, and tight conv_tol and CPHF
     tolerances. Add it to `tests/pyscf/analytic_hessian_references.py`;
     the aux loader comes from `ri_jk_gradient_references.py`.
   - **Gates:**
     - water and C1 H2O2, spherical 6-31G* with def2-universal-JKFIT, at
       the exact Hessian's atol (5e-9). A Cartesian JKFIT run is not a gate:
       its metric has cond 8e11 (`RI_JK_ROUTINE.md` step 9), and PySCF
       mixes Cholesky with `_pinv` on it;
     - the dipole-interchange and α_ab = α_ba checks under RI, with
       `raman`;
     - symmetry on (water C2v) against symmetry off;
     - MPI at 2 and 3 ranks against serial, at printed precision.
   - **`water_rhf_rijk_freq_631gd`.** Under `auto` it would switch to the
     analytic path. Pin it to `hessian numerical` as the semi-numerical
     control, and add an analytic twin.
6. **Docs.** Rewrite this file as the answer. Update `ANALYTIC_HESSIAN.md`
   (supported set), `FREQUENCY_CLOSURE_SCOPE.md` (B done) and
   `vault/Status`.

## Memory

Held at once, beyond the exact Hessian's O(N · nb²) matrices:

| Object | Size | Water/6-31G* | 40 atoms, nb 400, nocc 40, naux 1500 |
|---|---|---|---|
| Y_P (unpacked, as RI-K holds it) | naux · nb² | small | 1.9 GB |
| T^q_P = ip1^q_P C_o | 3 · naux · nb · nocc | small | 0.58 GB |
| r_ij^x, one occupied block of b | 3N · b · nocc · naux | small | 58 MB per i at b = 1 |

The exchange fit-response Gram streams over blocks of i from T, so its
r_ij^x never exists all at once. With D = C_o C_oᵀ factored, the K^x
products need Y_P C_o (naux · nb · nocc) instead of the unpacked Y_P. Use
that if Y_P binds.

ponytail: T and Y C_o are held whole. Past the budget, recompute the ip1
pass per i block (one 3c pass each). The 30–40-atom run in piece D decides
whether that is needed.

## Not in this scope

- **Range-separated fits** (attenuated kernels; `HgpDeriv2BlockKernel` is
  Coulomb only). They belong to the KS Hessian, Open Work item 12.
- **UHF and ROHF under RI:** item 12, and item 6 for ROHF.
- **Dynamic-α Raman:** piece C. It gets its RI form from K^x above once C
  lands on the exact path.
- **3c screening** for the second-derivative pass: the RI kernel work's
  deferred K2 (`RI_KERNEL_PERFORMANCE.md`).
