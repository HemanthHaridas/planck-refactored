# What is left before "cheaper frequencies" (Open Work item 7) can close?

Scope, open. Status lives in `vault/Status/`. It builds on
`docs/FREQUENCY_COST.md` (the semi-numerical Hessian made cheap),
`docs/ANALYTIC_HESSIAN.md` (the analytic RHF Hessian, now the default) and
`docs/ANALYTIC_PROPERTY_DERIVATIVES.md` (analytic IR and static Raman).

## Answer so far

**Three code pieces and one measurement close item 7. The UHF and KS
Hessians are a separate item.**

Item 7 closes when every frequency-type run the HF binary can do takes the
analytic Hessian, or, where it cannot, takes a semi-numerical Hessian whose
cost has been measured:

| Piece | Size | Blocked by |
|---|---|---|
| A. Imaginary-mode following through `hessian auto` | small | done 2026-12-02 |
| B. The RI-JK analytic Hessian, with IR and Raman | large | nothing |
| C. Analytic Raman at a laser wavelength (dynamic α) | medium | nothing |
| D. The scaling measurements: multi-node MPI, a 30–40-atom molecule, the analytic path's memory | measurement | cluster time |
| E. One pass for (A + B) and (A − B) in the dynamic response | small, optional | nothing |

**The UHF and KS analytic Hessians are not part of item 7.** They moved to
Open Work item 12 (decided 2026-12-02). Each is a Hessian of its own size:
UHF needs the spin-resolved CPHF, the UHF derivative Fock and the assembly.
KS also needs the XC second derivatives, f_xc in the response and the
grid-weight derivatives. Until then their frequency runs take the
semi-numerical Hessian, whose cost D measures.

## A. Imaginary-mode following through `hessian auto` (done 2026-12-02)

Imaginary-mode following used to call `Freq::compute_hessian` directly, so
it always took the semi-numerical Hessian. Both it and the frequency block
now call `Freq::compute_selected_hessian` (`src/freq/analytic_hessian.cpp`),
the one place the `hessian` keyword and `analytic_hessian_refusal` decide.

**Gate:** linear H2O / STO-3G, run under `hessian auto`
(`linear_water_imagfollow_analytic_sto3g`, core) and under `hessian
numerical` (`linear_water_imagfollow_numerical_sto3g`). Both follow the same
mode (2254.93i against 2254.90i cm⁻¹) and reach −74.9659012142 Eh to every
printed digit.

## B. The RI-JK analytic Hessian

With `scf_ri_jk` the SCF energy is the fitted one. Its exact Hessian needs
the derivatives of the fitted J and K, not the exact-integral ones the
analytic Hessian uses today. So `hessian auto` falls back to finite
differences of the RI gradient, which is exact for the RI energy
(`docs/RI_JK_ROUTINE.md` step 9). Scope: RHF, Cartesian and spherical, the
Coulomb kernel (HF exchange). Range-separated fits belong to the KS item.

**Reference:** PySCF's `df.hessian.rhf` (in the venv), element by element,
as `tests/pyscf/analytic_hessian_references.py` does for the exact Hessian.
Use spherical JKFIT or an RIFIT set for the gates. The Cartesian JKFIT
metric has cond 8e11 (`RI_JK_ROUTINE.md` step 9) and would make the
reference the noisy side.

### What it needs

1. **3c and 2c second-derivative integrals.**
   - **Kernel:** none new. `src/post_hf/ri/ri_block.h` already writes
     (ab|P) as (ab|P 1) with a unit s function (exponent 0) on the aux
     centre, and runs the 4-centre HGP block kernels. The second-derivative
     kernel `HgpDeriv2BlockKernel` (step 6b) therefore applies unchanged.
   - **3c:** its A, B and C blocks are the orbital-bra and aux derivatives.
     The unit function's own derivative vanishes, consistent with
     translational invariance.
   - **2c:** (P 1|Q 1) gives the P-P and P-Q blocks; Q-Q follows by
     symmetry.
   - **New code:** an RI block request for second derivatives and the
     loops, threaded and MPI-striped like the first-derivative ones.
   - **L limit:** aux L ≤ 6 raised by 2 stays inside `hgp_block::kMaxL`
     (2 MAX_L).
2. **The explicit RI two-electron Hessian.**
   - **J part:** with fit coefficients c = V⁻¹ρ, ρ_P = Σ (ab|P) P_ab, the
     terms are:
     - c·(3c)''·P;
     - −½ c·(2c)''·c;
     - the cross terms of first derivatives, (3c)'·V⁻¹·(3c)',
       (3c)'·V⁻¹·(2c)'·c and c·(2c)'·V⁻¹·(2c)'·c.
   - **K part:** the same with the occupied-factorized fitted tensors.
     PySCF's `_partial_hess_ejk` is the term list to match, one term at a
     time.
   - **Memory:** the K cross terms are the memory risk. PySCF holds
     naux × nocc × nao per atom block. Stream over atoms, as the RI gradient
     streams its γ3 (`build_ri_two_electron_gradient`).
3. **The fitted derivative Fock matrices G^x[P]** for all 3N coordinates
   (J^x and K^x of the fitted operator). They come from the existing 3c and
   2c first-derivative kernels, which today are contracted straight into
   the gradient. Their matrix-valued form must be added. Raman also needs
   the several-density form, as `_compute_derivative_fock` has for exact
   integrals.
4. **CPHF, assembly, IR and Raman: no change.** Under RI, `SCF::fock_batch`
   and `OrbitalHessian` already build the fitted operator. So the response,
   the oo-block term, the field route and the 2n+1 Raman assembly carry
   over once F^x and the explicit term are fitted.

### Gates

- Each new integral class against a five-point FD of the first-derivative
  kernel, as `planck-ri-3c-derivative-fd` does for the first derivatives.
- The explicit RI Hessian term against FD of the RI gradient's 2e term at
  fixed P.
- The assembled Hessian against PySCF `df.hessian.rhf`, every element, on
  water and C1 H2O2 (≤ 1e-8 Ha/Bohr²). Then against the semi-numerical RI
  frequencies already pinned (`water_rhf_rijk_freq_631gd`).
- Both exact property checks (∂μ two routes, ∂α_ab = ∂α_ba) under RI.
- MPI against serial at printed precision.

## C. Analytic Raman at a laser wavelength

With `laser_wavelength` the Raman activities use α(ω₀). The dynamic
response is the pair z = (u, v):

    (A + B) u − ω v = d,   (A − B) v − ω u = 0,

as `frequency_response_solver` solves it. u gives the symmetric response
density, and α_ab(ω) = −tr(P^a(ω) d^b). The 2n+1 rule still holds in the
quasienergy formulation, so ∂α_ab(ω)/∂x again needs only first-order
quantities: U^x, and u^a, v^a for the three fields.

**What changes from the static derivation:**

- **The v^a residual.** The second-order equation gains a residual R_v
  alongside R_u, contracted with v^b. It holds the (A − B)^x terms: orbital
  rotation of the antisymmetric response densities by U^x, and the
  exchange-only derivative K^x on those densities.
- **An exchange-only derivative channel** in `_compute_derivative_fock`
  for antisymmetric densities (Pj = null, a non-symmetric Pk). The batched
  Fock pass already gates raw K of an antisymmetric density; the derivative
  accumulator needs its own gate (each channel against FD of K at fixed
  density).
- **An antisymmetric known density** in the batched Fock pass, as
  `OrbitalHessian::minus` already uses.

**Gates:**

- **ω → 0:** the result equals the static ∂α to roundoff. This is exact
  and checks continuity of every new term.
- **Symmetry:** ∂α_ab(ω) = ∂α_ba(ω), as for the static case.
- **Against the semi-numerical run:** activities and Stokes cross-sections
  equal the semi-numerical run of `water_rhf_raman_532nm_631gd` within its
  step error, plus a C1 case.

Lifting the refusal then makes `hessian auto` take the analytic path for
laser Raman too.

## D. The scaling measurements

These need hardware, not code (`tests/benchmarks/CLUSTER_RUNBOOK.md`):

- **Semi-numerical MPI speedup** at 1/2/4/8/16 ranks on one and two nodes
  (`FREQUENCY_COST.md`, Not done). It still serves every fallback run (UHF,
  KS, PCM, correlated).
- **Analytic MPI scaling** on the same ranks. Only the integral passes
  split; the 1e terms, the ECP terms and the dense algebra are replicated,
  so they set its ceiling.
- **A 30–40-atom C1 molecule**, both methods, one node: confirms the trend
  behind the default (6.7× on 18 atoms).
- **The analytic path's memory.** It holds 3N matrices each of S^x, F^x and
  the derivative integrals, plus, with Raman, 3 × 3U known densities and
  9N dipole-derivative matrices: O(N · nb²). If the 30–40-atom run shows it
  binding, process the response columns in blocks. That costs one more
  integral pass per block, and the CPHF already solves in blocks.

## E. One pass for (A + B) and (A − B) (optional)

The dynamic response applies (A + B) and (A − B) as two batched Fock
passes per iteration (`frequency_response_solver`, a `ponytail:` note).
One pass carrying both channel sets halves the integral passes of every
dynamic-α solve: piece C's field responses, and the semi-numerical laser
Raman at every displacement. Gate: bitwise or roundoff-equal α(ω) on the
existing `pyscf-properties` cases.

## Order

A first: small, and imaginary-mode following is the one HF frequency path
that ignores the default. Then B: RI-JK is the production route for larger
molecules, where the analytic Hessian's lead grows. Then C, and E with it,
since C is its main beneficiary. D runs whenever cluster time exists,
alongside the code.

## Not in this scope

- The UHF and RKS/UKS analytic Hessians: Open Work item 12.
- Analytic MP2 and CC Hessians. They need second-order response, and the
  semi-numerical route stays theirs (`ANALYTIC_HESSIAN.md`, ruled out).
- A PCM Hessian (the cavity's second derivatives).
- Imaginary-mode following in `planck-dft` and under PCM (Open Work, nice
  to have).
