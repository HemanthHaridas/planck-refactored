# How does the analytic RHF Hessian give Raman activities at a laser wavelength?

Scope, open. Piece C of `docs/FREQUENCY_CLOSURE_SCOPE.md` (Open Work item 7).
Builds on `docs/ANALYTIC_PROPERTY_DERIVATIVES.md` (analytic IR and static
Raman) and `docs/RI_JK_HESSIAN.md` (the same under RI-JK). Today `raman`
with `laser_wavelength` is refused by `hessian analytic`, and `hessian auto`
falls back to the semi-numerical Hessian, which repeats a dynamic
polarizability solve at every displaced geometry.

## Answer so far

**Differentiate the response Lagrangian of α(ω), written in AO-invariant
form, along the orbital response U^x the Hessian already has. This needs
first-order quantities only (2n+1). One formula covers ω = 0, so it also
replaces the static Raman's "V_vo" derivation.**

What is new:
- the dynamic field responses (U^a, W^a), from the existing
  `frequency_response_solver`;
- an exchange-only derivative channel for antisymmetric densities, in both
  the exact and the fitted derivative Fock.

Everything else is matrices the Hessian already builds: U^x, F̄^x, S^x, the
dipole derivative integrals, and G^x of symmetric densities.

## The math

Conventions as in `src/populations/polarizability.h`:
- L = (A + B) acts as L X = Δε X + [G(2(M + Mᵀ))]_vo, with M = C_v X C_oᵀ
  and G = J − ½K.
- (A − B) acts as (A − B) X = Δε X − [K(M − Mᵀ)]_vo, with raw K.
- The dynamic response pair is

      (A + B) U^a − ω W^a = −d^a_vo,   (A − B) W^a − ω U^a = 0,

  that is, M(ω) z^a = (−d^a_vo, 0) with z = (U, W) and the symmetric
  M(ω) = [[A + B, −ω], [−ω, A − B]].
- α_ab(ω) = −4 d^a_vo·U^b.

**The Lagrangian.** α_ab is the stationary value of

    Λ_ab = 4 [ −d^a_vo·U^b − d^b_vo·U^a − T₊ − T₋ + ω (U^a·W^b + W^a·U^b) ],
    T₊ = U^a·(A + B) U^b,   T₋ = W^a·(A − B) W^b.

At the solution, z^aᵀ M z^b = −d^b·U^a, so Λ = −4 d^a·U^b. Λ is stationary
in z^a and z^b. Its dependence on the reference orbitals C is not
stationary, and that is why U^x enters.

**AO-invariant form** (A = M − Mᵀ, P = 2(M + Mᵀ), F̃ = Cᵀ F C):

    d^a_vo·U^b = tr(d^a Dᵇᵀ),   D^b = C_v U^b C_oᵀ
    T₊ = tr(Ǔ^aᵀ F̃_vv Ǔ^b) − tr(Ǔ^a F̃_oo Ǔ^bᵀ) + ¼ tr(P^a G[P^b])
    T₋ = tr(W̌^aᵀ F̃_vv W̌^b) − tr(W̌^a F̃_oo W̌^bᵀ) + ½ tr(A^a K[A^b])

The Δε terms use the full F̃_oo and F̃_vv blocks, so they hold in a
non-canonical basis as well.

**Differentiate at fixed amplitudes, with C(x) = C(1 + U^x).** U^x is the
Hessian's nuclear response, with U^x + U^xᵀ = −S^x_MO, so the orbitals stay
orthonormal. Then:
- the ω terms are vo dot products in an orthonormal basis, so they do not
  change;
- because Λ is stationary in z, the choice of the oo and vv blocks of U^x
  does not matter.

Writing Ď for an amplitude placed in its vo block of an nmo × nmo matrix,
Š = Ď + Ďᵀ and Ă = Ď − Ďᵀ:

    ∂(d^a_vo·U^b) = [Cᵀ ∂d^a C + U^xᵀ d^a_MO + d^a_MO U^x]_vo · U^b
    ∂F̃            = F̄^x + U^xᵀ ε + ε U^x,   F̄^x = Cᵀ(F^x + G[dP^x]) C
    ∂ ¼ tr(P^a G[P^b]) = ¼ tr(P^a G^x[P^b])
                         + tr(U^x Š^a G̃^b) + tr(U^x Š^b G̃^a)
    ∂ ½ tr(A^a K[A^b]) = ½ tr(A^a K^x[A^b])
                         + tr(U^x Ă^a K̃^b) + tr(U^x Ă^b K̃^a)

Here G̃^b = Cᵀ G[P^b] C, K̃^b = Cᵀ K[A^b] C, and G^x and K^x are the
explicit derivative two-electron builds at fixed density. Then

    ∂α_ab/∂x = 4 [ −∂(d^a·U^b) − ∂(d^b·U^a) − ∂T₊ − ∂T₋ ].

**Properties.**
- **Symmetric by construction** in a and b. So the static path's
  `alpha_derivative_asymmetry` check becomes vacuous; see the gates for
  what replaces it.
- **At ω = 0, W = 0** and the formula reduces to the static Raman. That
  limit is computed today by a different derivation (`property_derivatives`,
  R and V_vo), so the two must agree to roundoff: an independent check of
  the U^x, F̄^x, G^x and Δε terms.
- **The only genuinely new integral term is ½ tr(A^a K^x[A^b]).** J of an
  antisymmetric density vanishes, and so does its derivative.

## Steps

1. **Derivative Fock on channels.** Both derivative builds take
   `FockChannel`s {Pj, cj, Pk, ck}, as `fock_batch` does:
   - **exact:** `_compute_derivative_fock` already accumulates through
     `channel_accumulate`, which handles an antisymmetric Pk (gated in
     `fock_batch`);
   - **fitted:** `build_ri_derivative_fock` skips the J part when Pj is null,
     and assembles K^x as M + s Mᵀ and N + s Nᵀ, with s = ±1 the parity of
     Pk. The non-symmetric-density refusal becomes "Pk must be symmetric or
     antisymmetric".

   The existing density-list entries become thin wrappers.
   - **Gate:** each kind of channel against a five-point FD of the matching
     fixed-density build (`fock_batch`; `build_ri_k` / `build_ri_j`).
     Cover a symmetric RHF channel and a raw K of an antisymmetric density,
     exact (water and C1 H2O2) and fitted (C1 H2O2, Cartesian and
     spherical).
   - **Done.** Both builds take channels; the density-list entries wrap
     them.

     | Gate | Antisymmetric K^x vs FD (max element) | K^x + K^xᵀ |
     |---|---|---|
     | `planck-hessian-terms`, exact | 8.4e-13 (0.46) | 6.7e-17 |
     | `planck-ri-jk-hessian-fd`, cc-pVDZ / cc-pVDZ-RIFIT | 2.0e-11 (0.32) | 0 |
     | the same, spherical 6-31G* / def2-universal-JKFIT | 5.5e-12 (0.23) | 0 |

     The symmetric channels' gates are unchanged, and the analytic Hessian
     and Raman regression cases still pass, exact and RI-JK.
2. **The Lagrangian derivative** in `property_derivatives`, replacing the
   static R / V_vo block (one mechanism):
   - responses from `frequency_response_solver` on the RHF orbital-Hessian
     pair, or the static solver when ω = 0;
   - G^x on the three P^a and K^x on the three A^a in one derivative pass;
   - G[P^b] and K[A^b] in one `fock_batch`.
   - **Gates:**
     - at ω = 0, against the current static code, on every fixture of
       `ANALYTIC_PROPERTY_DERIVATIVES.md` (H2O2 Cartesian and spherical,
       CH4 Td, CH3I with ECP), to ≤ 1e-10. Run both side by side once,
       record the result, then delete the old block;
     - the existing static IR/Raman regression pins, unchanged.
   - **Done.** `property_derivatives` computes ∂α from the Lagrangian; the
     R / V_vo block, its G[C Q Cᵀ] pass and its separate G^x[P^f] pass are
     gone.
     - `polarizability.cpp` exposes the pair solve (`solve_frequency_response`,
       the stacked [U; W]) and the SCF's operator pair (`scf_response_pair`),
       which `frequency_response_solver` and the Hessian share.
     - Run side by side once at ω = 0 against the old derivation:

       | Fixture | Lagrangian vs old | old derivation's own a↔b asymmetry |
       |---|---|---|
       | H2O2 Cartesian 6-31G* | 2.5e-10 | 2.7e-10 |
       | H2O2 spherical 6-31G* | 7.9e-11 | 5.4e-11 |
       | CH4 Td, symmetry fill | 3.7e-11 | 2.2e-12 |
       | CH3I def2-SVP, iodine ECP | 2.7e-10 | 3.4e-10 |
       | H2O2 RI-JK, spherical | 7.9e-11 | 5.4e-11 |

       The two derivations differ by no more than the old one's own noise,
       so the ≤ 1e-10 target above was set too tight for the old side.
     - **Regressions:** the static analytic IR/Raman pins (H2O2, CH4,
       CH3I, RI-JK H2O2), the semi-numerical IR/Raman cases and the 13
       polarizability cases (static, 532 nm and 1064 nm α, the 532 nm
       Raman) all pass.
     - `alpha_derivative_asymmetry` is now ~0 by construction. The gate
       that replaces it is the ω = 0 comparison above.
3. **Lift the refusal and gate the dynamic case.** Drop the laser-wavelength
   refusal; `hessian auto` then takes laser Raman.
   - **Gates against the semi-numerical run of the same input**, at its step
     error:
     - `water_rhf_raman_532nm_631gd`, which is pinned to PySCF
       `polarizability_with_freq` at every displacement;
     - a C1 H2O2 case at 532 nm, spherical;
     - the same under RI-JK.
   - **Internal check:** with the response pair solved for the field at both
     +ω and −ω, α_ab(ω) = α_ba(−ω), so ∂α_ab(ω) = ∂α_ba(−ω). Since Λ is
     symmetric by construction, this is not independent; the ω = 0 gate and
     the semi-numerical comparison carry the weight.
   - `water_rhf_analytic_hessian_raman_laser_rejected` becomes an accepted
     analytic twin.
   - **Done.** The refusal is gone. Analytic against the semi-numerical
     run of the same input, every mode:

     | Case | Activities | IR | Depolarization | Cross-sections |
     |---|---|---|---|---|
     | `water_rhf_analytic_raman_532nm_631gd` (Cartesian) | 5.5e-4 (of 67) | 8.0e-4 | 6.9e-6 | 1.5e-5 (of 0.35) |
     | `h2o2_rhf_analytic_raman_532nm_631gd` (C1, spherical) | 8.2e-4 (of 85) | 9.9e-4 | 6.3e-6 | 8.5e-5 (of 2.4) |
     | `h2o2_rhf_rijk_analytic_raman_532nm_631gd` (RI-JK) | 8.2e-4 (of 85) | 9.9e-4 | 6.3e-6 | 8.5e-5 (of 2.4) |

     Units are Å⁴/amu, km/mol and 1e-30 cm²/sr. These are the
     semi-numerical step errors, the same size as for static Raman
     (`ANALYTIC_PROPERTY_DERIVATIVES.md`). The cross-section differences
     come mostly from the 0.07–0.09 cm⁻¹ frequency step error.
     - **Water references.** The water twin's expected values are those of
       `water_rhf_raman_532nm_631gd`, which is pinned to pyscf-properties
       `polarizability_with_freq` at every displacement. That case now
       sets `hessian numerical`, the semi-numerical control.
     - **No other case moved.** It was the only regression input that
       would switch under `hessian auto`; the other `laser_wavelength`
       inputs are energy-only α runs.
     - **MPI.** H2O2 at 532 nm under 3 ranks equals serial to roundoff:
       activities 4.1e-13, IR 1.2e-12, frequencies 6.8e-12 cm⁻¹. Checked
       by hand, not a registered case.
4. **Docs.** Rewrite this file as the answer. Update
   `ANALYTIC_PROPERTY_DERIVATIVES.md` (Not done) and
   `FREQUENCY_CLOSURE_SCOPE.md` (C done), and `vault/Status`.

## Cost

Per frequency run, beyond static Raman:
- the dynamic solve is a 2 × 3-column GMRES on (A + B) and (A − B), with one
  batched Fock pass per iteration (piece E would halve that);
- one more derivative pass for the three antisymmetric densities, folded
  into the same pass as the symmetric ones;
- one more `fock_batch` channel set (K[A^b]).

## Not in this scope

- Resonance Raman (damped, complex-ω response).
- UHF, RKS and UKS: they follow their analytic Hessians, item 12.
- Piece E, one pass for (A + B) and (A − B), is separate and optional.
