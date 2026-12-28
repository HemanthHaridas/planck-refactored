# The analytic ROHF Hessian

Open Work §1 step 3 (item 12's ROHF entry). Status: scoped 2026-12-28, not
started. ROHF frequencies run on the semi-numerical Hessian today
(`analytic_hessian_input_refusal`: "it is RHF and UHF only").

## Short answer

Differentiate the ROHF gradient, which is already exact and PySCF-gated:

    E^x = tr(h^x P) + ½ (μν|λσ)^x Γ − tr(S^x W),   W = Pα Fα Pα + Pβ Fβ Pβ.

Along y the stationary ROHF solution moves by the common-orbital response
C^y = C U^y, where U^y = κ^y − ½ S^y_mo. Here κ^y is antisymmetric and nonzero
only in the three nonredundant blocks (closed→open, closed→virtual,
open→virtual). Rotations inside the closed, open or virtual spaces change
neither Pσ nor W, so the −½ S^y choice for them is free. Then

    H_xy = E^{xy}|_(P, W fixed) + V_nn^{xy}
         + Σσ tr(F^x_σ dPσ^y) − tr(S^x W^y),

with

    dPσ^y = C (U^y nσ + nσ U^yᵀ) Cᵀ                      (nσ the 0/1 spin occupations)
    W^y   = Σσ [dPσ^y Fσ Pσ + Pσ Fσ dPσ^y + Pσ (F^y_σ + Gσ[dP^y]) Pσ]
    Gσ[dP] = J[dPα + dPβ] − K[dPσ]
    F^x_σ = h^x + G^x_σ[P]                               (derivative integrals, fixed P)

No orbital energies appear. That matters because ROHF orbitals do not
diagonalize their spin Focks, which is why the canonical UHF assembly
(`analytic_rhf_hessian`, `e_occ`, `esum`, the ε-weighted `D1e`) cannot be
reused for ROHF.

**κ^y.** The ROHF orbital gradient is g_pq = Σσ 2(nσ_q − nσ_p) F̃σ_pq, with
F̃σ = Cᵀ Fσ C (the rule the polarizability uses with Fσ → D). Its total
y-derivative at κ = 0, in the frame C(1 − ½ S^y), is

    b^y_pq = Σσ 2(nσ_q − nσ_p) [Cᵀ (F^y_σ + Gσ[dPσ^{S,y}]) C − ½ (S^y Fσ + Fσ S^y)]_pq,
    dPσ^{S,y} = −½ C (S^y nσ + nσ S^y) Cᵀ.

Stationarity, 2A κ^y + b^y = 0, gives **A κ^y = −½ b^y**, with A =
`OrbitalHessian::rohf` (½ ∂²E). The factor ½ is where a sign or scale error
would most likely creep in; gate 1 below catches it.

## What carries over unchanged

- Explicit terms (`analytic_rhf_hessian`, the block ending at the ECP term):
  `_compute_1e_hessian(P, W)`, `_compute_eri_hessian(Pα, Pβ)`,
  `_compute_ecp_hessian(P)`, `nuclear_repulsion_hessian`. ROHF passes its own
  W. Build W in the working basis and lift it once, as `compute_rohf_gradient`
  does (vault "Gradients and GeomOpt", spherical ROHF: lifting the factors
  separately is wrong in the spherical basis).
- S^x, F^x_α, F^x_β: the UHF derivative-Fock build inside
  `solve_uhf_nuclear_response`. Extract it as one function that returns
  (S1, F1, F1b) and is called by both UHF and ROHF. It must not be copied.
- Gσ[·]: `response(calc, shell_pairs, dP, /*uhf=*/true)`, one batched pass.
- The block solve: `solve_cphf_block` on `OrbitalHessian::rohf` (its `apply`
  is batched; `diagonal()` preconditions).
- Symmetry-unique columns and `fill_symmetry_images`: every term above is
  covariant.
- IR: ∂μ_k/∂y = the explicit dipole-derivative term on P (as now) −
  tr(d_k Σσ dPσ^y). The field route is a check only: the static ROHF
  responses already exist (`rohf_polarizability`).

## Steps

1. Extract the UHF S^x / F^x_σ builder. UHF Hessian bitwise unchanged
   (`water_cation_uhf_*analytic_hessian*` logs through `tests/log_gate.py`).
2. `rohf_nuclear_response`: the RHS b^y for the requested columns (one
   batched G pass on dPσ^{S,y}), then the block solve for κ^y.
3. `analytic_rohf_hessian`: explicit terms with the ROHF W, then the response
   assembly above (one more batched G pass on dPσ^y).
4. IR from dPσ^y.
5. Admit ROHF in `analytic_hessian_input_refusal` and in `hessian auto`. Keep
   refusing ROHF Raman (step 6 of §1), ROHF RI-JK (the fitted ERI Hessian twin
   is RHF only) and ROHF PCM (no ROHF PCM SCF).

## Validation

PySCF 2.15 has no ROHF Hessian (`pyscf.hessian`: rhf, uhf, rks, uks). It does
have the ROHF analytic gradient (`pyscf.grad.rohf`), which the ROHF gradient
gates already pin Planck to.

1. **Closed-shell limit:** a singlet run through the ROHF code equals the RHF
   analytic Hessian to ≤ 1e-10 Ha/Bohr². This checks the ½ in A κ = −½ b and
   the occupations. With every nσ_open empty the RHS is the RHF one with
   f = 2.
2. **Against PySCF:** five-point central differences (h = 1e-3 Bohr) of
   PySCF's analytic ROHF gradient, every element. Fixtures: OH / STO-3G (the
   existing `oh_rohf_freq_sto3g` geometry), the C1 water cation in Cartesian
   6-31G and spherical 6-31G\*, and CH3 / 6-31G\* (C1). Expected ~1e-7
   Ha/Bohr², which is the finite differences' own noise. Measure the noise by
   halving h, as for the ROHF polarizability.
3. **Against Planck's semi-numerical ROHF Hessian:** frequencies to ≤ 0.1 cm⁻¹
   and IR intensities to the semi-numerical step error. The existing
   `oh_rohf_freq_sto3g` and `h2o_cation_rohf_spherical_freq_631gd` move to
   `hessian auto` = analytic and keep their PySCF pins. Add a
   `hessian numerical` twin so the semi-numerical path stays covered.
4. One symmetry-on case (OH, C∞v → its abelian subgroup) to exercise the
   images, and an ECP radical if one converges cleanly. Open Work lists that
   gate as missing for KS too.

## Not in scope

ROHF Raman and the dynamic α (they need the ROHF (A − B), §1 step 6); ROHF
RI-JK (needs the fitted UHF-type ERI Hessian, which UHF lacks too); ROMP2
Hessians.
