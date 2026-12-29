# Scope: analytic Raman for UHF, then ROHF

Scoped 2026-12-28. Open Work §4 (item 12, "UHF Raman") and §1 (ROHF, after
6a). Builds on `docs/ANALYTIC_PROPERTY_DERIVATIVES.md` and
`docs/ANALYTIC_DYNAMIC_RAMAN.md` (the RHF route),
`docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md` (the UHF Hessian and IR) and
`docs/ROHF_ANALYTIC_HESSIAN.md` (the ROHF Hessian and IR).

## Short answer

- **What exists.** Analytic Raman is RHF only: `property_derivatives`
  (`src/freq/analytic_hessian.cpp`) differentiates the response Lagrangian of
  α(ω) along the nuclear orbital response U^x the Hessian already has
  (2n+1: no second-order solve). UHF and ROHF Raman run on the
  semi-numerical Hessian, correct and gated against PySCF
  (`water_cation_uhf_ir_raman_631gd`; the ROHF cases of
  `docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md` Part A), and the analytic
  Hessian refuses them ("Raman activities are RHF only").
- **What is new.** For UHF, the same Lagrangian per spin: everything it needs
  exists (per-spin U^x, field responses, the dynamic pair, per-spin
  derivative Fock channels). For ROHF, two things the RHF and UHF forms do
  not have: no orbital energies (the ε terms become full-Fock terms, as in
  the ROHF Hessian), and a field gradient b and a metric M that are not the
  plain vo dipole block and the identity.
- **One mechanism, not three.** All three Lagrangians are the derivative of
  the same object, the orbital Hessian's bilinear form H(X, Y) and the field
  gradient, for a reference given by per-spin orbitals C_σ, occupations n_σ
  and spin Focks F_σ. UHF has independent generators per spin; ROHF ties
  them (one κ for both); RHF is UHF with equal spins. Build that derivative
  once, in a non-canonical (full-F̃) form, and drive it from UHF first, then
  ROHF. The existing RHF code stays until the generic one reproduces it.
- **The gain is speed only.** The analytic RHF Hessian with Raman ran an
  18-atom C1 molecule in 28.3 s against 135.8 s semi-numerical. The
  semi-numerical UHF and ROHF Raman cases are this scope's gates.
- **Size:** about 300–400 lines in `analytic_hessian.cpp` and the
  derivation's unit checks, about ten cases. UHF first (its pieces all exist),
  then ROHF (its field responses must be added to the Hessian path).

## The Lagrangian, in one form

For a reference with per-spin orbitals C_σ (orthonormal), occupations n_σ
(diagonal 0/1) and spin Focks F_σ, a rotation generator X_σ per spin (UHF:
independent; ROHF: X_α = X_β = X over its three blocks; RHF: X_α = X_β over
vo). Write F̃_σ = C_σᵀ F_σ C_σ with **all** its blocks.

The orbital Hessian along real rotations, as a bilinear form (the
`OrbitalHessian` convention A = ½ ∂²E, so this is 2 × A):

    H₊(X, Y) = Σ_σ tr(F̃_σ · ½([X_σ,[Y_σ,n_σ]] + [Y_σ,[X_σ,n_σ]]))
             + Σ_σ tr(D_σ(X) · (J[D_α(Y) + D_β(Y)] − K[D_σ(Y)])),
    D_σ(X) = C_σ [X_σ, n_σ] C_σᵀ,

and along imaginary rotations (the (A − B) of `apply_rohf_pair`, the RHF/UHF
`apply_pair` minus half), with symmetric Λ_σ:

    H₋(Λ, Λ') = −Σ_σ tr(F̃_σ · ½([Λ_σ,[Λ'_σ,n_σ]] + [Λ'_σ,[Λ_σ,n_σ]]))
              + Σ_σ tr(A_σ(Λ) · K[A_σ(Λ')]),
    A_σ(Λ) = C_σ [Λ_σ, n_σ] C_σᵀ  (antisymmetric: J vanishes).

The field gradient is b^a(X) = Σ_σ tr(d^a D_σ(X)), d^a = ⟨μ|r_a|ν⟩. The
metric M is diagonal in the packing, from ⟨0|[O_k⁺, O_l]|0⟩: the identity
per spin for UHF (and RHF in its own packing), n_p − n_q (2 virtual ← closed,
1 virtual ← open, 1 open ← closed) for ROHF's tied generator
(`OrbitalHessian::metric`). The dynamic pair
(A + B)U − ωMW = −b, (A − B)W − ωMU = 0 then has the stationary Lagrangian

    Λ_ab = c [ −b^a·U^b − b^b·U^a − ½H₊(U^a, U^b) − ½H₋(W^a, W^b)
               + ω (U^a·M W^b + W^a·M U^b) ],      α_ab = Λ_ab at the solution,

with c the convention's prefactor (RHF 4 on vo amplitudes, UHF 2 per spin,
ROHF ½ on its packing). Fix c, and every sign above, by the closed-shell
gates below, not by derivation alone: the RHF SOSCF scale went wrong twice
(`docs/SOSCF.md` invariant 2).

**Differentiate at fixed amplitudes, with C_σ(x) = C_σ(1 + U^x_σ).** U^x_σ is
the Hessian's nuclear response, U^x + U^xᵀ = −S^x_MO. As for RHF:
- the ω and metric terms are dot products of amplitudes in an orthonormal
  basis, and M depends only on occupations, so they do not change;
- Λ is stationary in (U, W), so the redundant blocks of U^x (oo and vv for
  UHF; closed–closed, open–open, virtual–virtual for ROHF) do not matter.
  Use −½ S^x there, as the Hessians do.

Then, with ∂F̃_σ = C_σᵀ(F^x_σ + G_σ[dP^x])C_σ + U^xᵀ_σ F̃_σ + F̃_σ U^x_σ (no ε:
the full F̃, valid for non-canonical orbitals), the terms are:

    ∂ Fock part of H±  = ± Σ_σ tr(∂F̃_σ · Q_σ),   Q_σ the fixed double commutators;
    ∂ two-electron     = Σ_σ tr(D^a_σ G^x_σ[D^b]) + U^x terms from ∂D = C(U^x d + d U^xᵀ)Cᵀ,
                         and for H₋ tr(A^a_σ K^x[A^b_σ]) + its U^x terms;
    ∂ b^a_σ(U^b)       = tr(∂d^a D^b_σ) + tr(d^a ∂D^b_σ),

where G^x and K^x are the explicit derivative two-electron builds at fixed
density (`derivative_fock` on channels: `{Pt, 1, Pσ, −1}` per spin for
symmetric densities, `{null, 0, Aσ, 1}` raw K for antisymmetric ones; both
exist since `docs/ANALYTIC_DYNAMIC_RAMAN.md`). With canonical RHF orbitals the
∂F̃ form reduces to the RHF doc's ε form; that identity is the first unit gate.

## Part 1: UHF

Everything the Lagrangian needs is already built by the UHF Hessian
(`analytic_rhf_hessian` on a UHF reference, `docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md`):
per-spin U^x (one block solve), per-spin S^x and F^x_σ
(`spin_derivative_focks`), the static field responses (UHF IR uses them), and
the derivative Fock on per-spin channels. The dynamic responses come from
`solve_frequency_response` on `scf_response_pair` (UHF), as for RHF.

Steps:
1. **The generic derivative.** One function, the derivative of Λ_ab at fixed
   amplitudes along U^x, for per-spin (C_σ, n_σ, F̃_σ) with a generator map
   (independent per spin, or tied). Inputs: U^x_σ, ∂F̃_σ, the field
   amplitudes, and the derivative-Fock results for the field densities. It
   batches all fields' densities into one `fock_batch` and one derivative
   pass, as the RHF block does.
2. **UHF wiring** in `property_derivatives`: U^x per spin, the field
   densities per spin (symmetric for U, antisymmetric for W), the 3 × 3
   ∂α/∂x per solved column, the symmetry fill (`property_transform`), MPI
   striping as RHF.
3. **Lift the refusal** for UHF Raman (`analytic_hessian_input_refusal` and
   `analytic_hessian_refusal`), static and dynamic. Flip
   `water_uhf_raman_analytic_hessian_rejected` to a positive case.

Gates:
- **Closed-shell limit (exact):** the generic function on an RHF reference
  driven as UHF with equal spins equals the RHF `property_derivatives`
  ∂α/∂x to ≤ 1e-10 per element, static and at 532 nm, C1 H2O2 / spherical
  6-31G* (unit test). This fixes c and the signs.
- **Against the semi-numerical UHF Raman** of the same input (pinned to
  PySCF): `water_cation_uhf_ir_raman_631gd` (static, Cartesian 6-31G*), the
  same at 1064 nm (a new semi-numerical pin, below the first pole), the C1
  water cation spherical 6-31G*; atol 5e-3 Å⁴/amu, the step error, as the RHF
  analytic cases.
- **Symmetry:** C2v water cation with symmetry on equals symmetry off.
- **Internal:** ∂α_ab/∂x = ∂α_ba/∂x (`alpha_derivative_asymmetry`); the
  dipole-derivative routes already agree for UHF.
- **Unchanged:** every RHF analytic IR/Raman results JSON bitwise.

Not in Part 1: UHF with RI-JK (no fitted UHF ERI Hessian twin; refused as
now), UKS (needs the third XC derivative k_xc and the nuclear derivative of
f_xc), PCM.

## Part 2: ROHF

The ROHF Hessian (`analytic_rohf_hessian`) has U^y on `OrbitalHessian::rohf`
(redundant blocks −½ S^y), per-spin S^y and F^y_σ, and IR by the nuclear
route only. What ROHF adds to Part 1:
- **Field responses on the Hessian path.** The ROHF α solve lives in
  `rohf_polarizability` (static: `OrbitalHessian::rohf`; dynamic:
  `apply_pair` with `metric()`). Factor its b construction
  (b_pq = 2(n_q − n_p) d_pq on the packing) and its solve so the Hessian
  calls the same code; one mechanism, not a copy.
- **Tied generators.** The generic function with X_α = X_β = X over the three
  blocks, so the per-spin sums share one amplitude and the two-electron terms
  use J[Dα + Dβ] − K[Dσ] with Dσ = C[X, nσ]Cᵀ.
- **No ε anywhere.** ROHF orbitals do not diagonalize F_σ, so only the full
  ∂F̃_σ form is valid. This is why the generic function is written that way
  from the start, and why the RHF ε form cannot simply be reused
  (`docs/ROHF_ANALYTIC_HESSIAN.md`, "Why the UHF assembly could not be
  reused").
- **The metric** is constant (occupations only), so it contributes no
  derivative term; the field gradient b does, through ∂d and ∂D.
- **IR field route** becomes available as a by-product (the field responses
  exist): add the field-route dipole derivative and `dipole_interchange`
  for ROHF, which today prints −1.

Steps:
1. Factor the ROHF field gradient and solves out of `rohf_polarizability`
   for reuse.
2. Drive the generic derivative with tied generators from
   `analytic_rohf_hessian`; per solved column ∂α/∂x; symmetry fill.
3. Lift the ROHF Raman refusal on the analytic Hessian (`hessian auto` then
   takes it instead of the semi-numerical route).
4. The ROHF field-route IR and its interchange check.

Gates:
- **Closed-shell limit:** singlet ROHF H2O2 / spherical 6-31G* analytic Raman
  equals the RHF analytic Raman to every printed digit, static and 532 nm
  (the singlet ROHF Hessian already equals RHF's to 7.8e-11).
- **Against the semi-numerical ROHF Raman** (pinned to the PySCF route with
  the prototype's ROHF α): `water_cation_rohf_ir_raman_631gd`,
  `water_cation_rohf_raman_1064nm_631gd`, `oh_rohf_ir_raman_631g`, plus a
  spherical C1 water cation; atol 5e-3.
- **Symmetry:** C2v water cation, symmetry on equals off.
- **IR routes:** nuclear and field dipole derivatives agree to ≤ 1e-8.
- **Unchanged:** the ROHF Hessian, frequencies and IR bitwise; every RHF and
  UHF case.

Not in Part 2: ROHF with RI-JK (no fitted ERI Hessian twin beyond RHF), ROHF
PCM (no ROHF PCM SCF).

## Optional: RHF onto the generic function

Once Parts 1 and 2 pass, the RHF Raman block could call the generic function
(equal spins, independent or tied: both reduce to RHF). Only if the RHF
analytic Raman results stay within 1e-10 of today's and the timings do not
regress; otherwise keep the ε form for RHF and say so in this doc's answer.

## Cost to measure

- The UHF and ROHF frequency runs with `raman`, analytic against
  semi-numerical, on a larger C1 radical (e.g. C2H5 or the C1 water-cation
  dimer / 6-31G*), one rank, idle machine, as the RHF table in
  `docs/ANALYTIC_PROPERTY_DERIVATIVES.md`.

## Exit

The answer doc replaces this scope (`docs/ANALYTIC_PROPERTY_DERIVATIVES.md`
gains the UHF and ROHF sections, or a sibling answer doc); Open Work §4 item
12 ("UHF Raman") and §1 (ROHF) record it; the teaching guide's Section 21
Raman text and status rows follow.
