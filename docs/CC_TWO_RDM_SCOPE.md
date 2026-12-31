# How should Planck build the CC 2-RDM, and what decides its form?

Status lives in `vault/Status/Open Work.md`. This is the 2-RDM part of step 3d
of `docs/CC_LAMBDA_SCOPE.md`; the 1-RDM is done (RCC and UCC, `cc_density`).

## Answer (proposed)

Emit the ∂L/∂v kernels the way the 1-RDM kernels are emitted, and gate them.
That part does not depend on any consumer and is cheap. Leave how the 2-RDM is
stored and contracted to the analytic CC gradient. The gradient is the only
consumer that needs Γ itself: energies, dipoles and natural orbitals need only
the 1-RDM. The gradient's two contractions decide the storage (below).

| Step | What | Depends on |
|---|---|---|
| 1 | ∂L/∂v kernels, RCC and UCC, any rank; emit gate | nothing |
| 2 | Runtime evaluation, a self-check and a PySCF gate | step 1 |
| 3 | Storage, AO back-transformation, orbital Lagrangian | the CC gradient scope |

## What exists

- **Python.** `density_terms(lag, spin)["v"]` (and `v_aaaa`, `v_abab`,
  `v_bbbb` for UCC) gives ∂L/∂v per space block. `rcc_rdms`/`ucc_rdms`
  in `test_lambda_density.py` assemble the total Γ by the chain rule through
  E = E_ref(h, g) + L(f(h, g), v(g)). Against PySCF `make_rdm2`: RCC
  ≤ 2.5e-10 (our spatial λ against PySCF's λ), UCC ≤ 1.1e-16. The energy
  from the RDMs matches E_CC to ≤ 8e-12.
- **The 1-RDM path in Planck**, which step 1 reuses unchanged:
  `print_cpp_planck(..., density=True)`, the `density_` symbol tag,
  `GeneratedDensityKernels` and `make_generated_density_kernels(rank, ucc)`.
- **Planck's MO integral storage**: 7 physicist blocks (`oooo`, `ooov`,
  `oovv`, `ovov`, `ovvo`, `ovvv`, `vvvv`); the other patterns are read
  through <pq|rs> = <qp|sr> = <rs|pq>.
- **The MP2 gradient's two-particle density** is a dense AO buffer
  (`RMP2Lagrangian::dm2buf_full`, n_ao⁴, dense path only), contracted with
  derivative integrals. It is the one 2-RDM consumer in the tree.

## Size of the work

Measured (general-Fock L, terms with an f_ov factor dropped as for the 1-RDM):

| | Nonzero ∂L/∂v blocks | Terms |
|---|---|---|
| RCC CCSD | 13 of 16 | 141 (`oovv` 68, `ovoo` 19, `ovvv` 17, …) |
| RCC CCSDT | 13 of 16 | 976 (`oovv` 482, `ovoo` 132, `ovvv` 128, …) |
| UCC CCSD | `v_aaaa` 7, `v_abab` 13, `v_bbbb` 7 | 312 |

For comparison, Λ-CCSDT has 2,281 terms. One evaluation of ∂L/∂v should cost
about one Λ iteration, and it runs once. Its largest block is
∂L/∂v_vvvv, a product of two o²v² arrays into v⁴ (λ2 · τ at CCSD): o²v⁴, the
cost of the T ladder.

## Step 1: the kernels

- `density=True` emits `v_<block>` targets beside `f_<block>`, from the same
  `density_terms` call. UCC gives `v_aaaa_*`, `v_abab_*` and `v_bbbb_*`.
- No UCC fold, as for the 1-RDM. A same-spin ∂L/∂v block couples only
  through its antisymmetrized part, because v_aaaa is ⟨pq‖rs⟩, so it could
  be folded and stored antisymmetrized. That is a later saving, not needed
  for correctness.
- **Gate:** `test_density_emit.py` gains the v blocks. They are compared with
  the Python ∂L/∂v to ≤ 1e-12 at RCC and UCC ranks 2–3, on the existing
  fixtures, with a mutation check.

## Step 2: evaluation and gates

- **Self-check (no reference needed).** L is linear in (f, v) jointly: every
  term has exactly one f or v factor. So for any t and λ,
  Σ ⟨f, ∂L/∂f⟩ + Σ ⟨v, ∂L/∂v⟩ = L, and L = E_corr at convergence. Planck can
  log the difference. It catches a dropped or mis-bound kernel term, but not
  a wrong λ, since L does not depend on λ when R = 0.
- **PySCF gate, which does test λ.** Convert PySCF's `make_rdm2` (and
  `make_rdm1`) into ∂L/∂v by inverting the chain rule in the reference
  script, then compare the rms of each folded block. Block rms does not
  change with orbital phases, the same reason the 1-RDM gate uses it. Use
  water/6-31G RCCSD and OH/6-31G UCCSD, the 1-RDM fixtures.
- **What is logged:** the rms of each folded ∂L/∂v block and the Euler
  residual, read by the runner like the 1-RDM metrics.

## Step 3: what the gradient decides

Analytic CC gradients contract Γ twice:

1. **With the derivative ERIs, in the AO basis.** That needs Γ
   back-transformed. Planck's MP2 gradient does this with a dense n_ao⁴ AO
   buffer, which fits only small systems. The alternative is to build it
   for a few bra shells at a time, as the double-hybrid gradient does
   (`contract_dh_eq47_direct` with `two_electron_gradient_folded`).
2. **In the orbital Lagrangian** X_pq = Σ Γ_prst g_qrst. This is an n⁵-type
   contraction, v⁵ through the vvvv block.

These decide the storage:

- **Folded onto the 7 stored blocks.** Every symmetry image is summed into
  the block Planck stores, so Γ costs what the integrals cost. On the water
  dimer in cc-pVTZ (v = 106) Γ_vvvv is ~1 GB, next to the ~1 GB of vvvv
  integrals.
- **Γ_vvvv never formed.** At CCSD it is λ2 · τ, two o²v² factors, so both
  contractions can use the factors directly: half-transform each to the AO
  basis (o² × n_ao²), and the v⁵ Lagrangian term becomes an o²v³ product.
  PySCF forms `dvvvv`; this would not. Whether the factored form holds at
  rank ≥ 3 is an open question for the gradient scope.
- **The separable reference parts are never stored.** The total Γ adds
  products of D with δ_ij (`Y[:, :, i, i] += 2 Lf`, …). Consumers apply them
  analytically, as the MP2 gradient applies its separable terms.

This is why step 3 belongs to the gradient scope: the AO contraction and the
Lagrangian are its design, and a stored 2-RDM built before them would likely
be rebuilt.

## Not in this scope

The CC gradient itself (orbital Lagrangian, Z-vector, derivative
contractions), relaxed densities, two-electron properties, ROHF references and
frozen core.

## Risks

- **A wrong factor in C++ still gives a plausible Γ.** Only the PySCF gate
  catches it. The Euler check catches kernel-level defects only.
- **Memory** if Γ_vvvv is formed (step 3, first bullet).
- **The f_ov dropping.** ∂L/∂v terms that keep an f_ov factor are zero
  on Planck's reference. Dropping them is exact for Planck's Γ, but the
  chain-rule assembly must not reintroduce f_ov terms from the 1-RDM side.
  The PySCF gate checks this.
