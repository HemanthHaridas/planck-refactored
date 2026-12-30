# What do MP2 and coupled cluster need to accept an ROHF reference?

Scope, opened 2026-11-10. Status lives in `vault/Status/Open Work.md`
(priority 6). It expires when the work lands; rewrite it then as the answer.

## Where it stands (2026-12-24)

**ROMP2 energies, analytic gradients, geometry optimization and frequencies
work, Cartesian and spherical.**
ROHF-CC and ROHF-(T) do not exist yet.

| Piece | Status | Gate |
|---|---|---|
| Semicanonical transform | done | `planck-semicanonical-rohf` |
| ROMP2 energy | done | PySCF `mp.RMP2` on ROHF, every printed digit (OH, water⁺; Cartesian, spherical, `mp2_frozen 1`) |
| ROHF orbital Hessian | done | `planck-rohf-orbital-hessian`: FD of the ROHF energy (≤ 8.5e-10 rel.) and orbital gradient (≤ 1.1e-12) |
| ROHF Z-vector | done | the dense solve, ≤ 4.4e-11 rel. |
| ROMP2 analytic gradient | done | FD of PySCF ROMP2 energies, every printed digit (atol 3e-8 Ha/Bohr): C1 water⁺ Cartesian and spherical, C1 CH3 spherical; FD of Planck's own energy to 1.0e-10 (`planck-romp2-gradient`) |
| ROMP2 geomopt | done | E_opt equal to the geomeTRIC GAU_TIGHT minimum of PySCF ROMP2 (driven by its energy FD) to every printed digit, C1 water⁺ Cartesian |
| ROMP2 frequencies | done | semi-numerical Hessian equal to PySCF's (central differences of its energy-FD gradient, h = 5e-3 Bohr) to 0.01 cm⁻¹, C1 water⁺ spherical |
| Frozen-core ROMP2 gradient | done | FD of PySCF frozen-core ROMP2 energies to ≤ 8.7e-9 Ha/Bohr (OH, C1 water⁺ Cartesian and spherical, CH3 with a frozen virtual; `docs/ROMP2_FROZEN_CORE_GRADIENT.md`) |
| ROHF-CCSD, determinant space | done | PySCF `cc.UCCSD` on ROHF, every printed digit (OH, NH2 / STO-3G; step 3) |
| ROHF-CCSD at size (generated UCC), Λ, 1-RDM | done | PySCF `cc.UCCSD` and `make_rdm1` on ROHF and FCI at full rank, every printed digit (`docs/ROHF_CC_GENERATED_SCOPE.md` step 1) |
| ROHF-CCSD(T) | done | PySCF UCCSD(T) on semicanonical orbitals, every printed digit (OH, water⁺, CH3); Psi4 `ccenergy` on OH (`docs/ROHF_CC_GENERATED_SCOPE.md` steps 2 and 3) |

Either MP2 keyword on an ROHF reference runs ROMP2, as PySCF's `mp.MP2` /
`mp.RMP2` on an ROHF object does. RI-MP2 derivatives refuse ROHF, as before.
The regression cases are in `tests/inputs/regression/rohf_correlation/`;
references in `tests/pyscf/romp2_references.py` (energies),
`tests/pyscf/romp2_gradient_references.py` (gradients) and
`tests/pyscf/romp2_geomopt_freq_references.py` (geomopt, frequencies).

**Next:** nothing on the energy side. ROHF-CC gradients are out of scope; ROHF
PCM waits on the PCM orbital-Hessian term.

## The one constraint that shapes everything

ROHF orbitals are canonical for neither spin Fock. The standard route is
**semicanonicalization**: diagonalize each spin's Fock within that spin's
occupied block and its virtual block. Afterwards f_oo and f_vv are diagonal
per spin, but **f_ov is not zero** (the ROHF condition makes only the
effective Fock's ov block vanish). So:

- **ROMP2** (PySCF's ROHF `RMP2`, "ROHF-MBPT2"; Knowles et al., CPL 186, 130
  (1991)): UMP2 doubles on the semicanonical orbitals plus the singles
  Σ |f_ia|² / (ε_i − ε_a). Closed form; done.
- **ROHF-CCSD**: UCCSD on semicanonical orbitals with f_ov ≠ 0. Every CC
  tensor and generated kernel in Planck assumes f_ov = 0, so they must gain
  the f_ov terms. The determinant-space solver needs none (step 3).

## How the ROMP2 gradient works

**One-particle terms.** Every one-particle piece of the energy (the doubles
γ¹, the singles, the Z-vector term and the HF energy) has the form
Σ_σ tr(F_σ Γ_σ). Per spin, in that spin's MO basis (γ_σ, n_σ the occupation,
f_σ = Cᵀ F_σ C with all its blocks, f_ov included), its derivative with
respect to an orbital rotation is

  Y_σ = 2(γ_σ f_σ + n_σ g_σ),  g_σ = Cᵀ (J(Γ_α + Γ_β) − K(Γ_σ)) C.

The doubles' MO-ERI dependence adds 2 Cᵀ S Imat_σᵀ C from UMP2's orbital
Lagrangian. The singles enter with γ_ia = t_ia, γ_ab = Σ_i t_ia t_ib and
γ_ij = −Σ_a t_ia t_ja, where t_ia = f_ia / (ε_i − ε_a).

**Z-vector and overlap term.** Summed over spins in the common ROHF basis,
the antisymmetric part of Y is the right-hand side of the ROHF Z-vector;
its symmetric part is the overlap term.

**Semicanonical rotations.** They need no response of their own. Both
amplitude sets are stationary, and the functional is invariant to rotations
within each spin's occupied and virtual spaces. The closed–closed,
open–open and virtual–virtual rotations are such rotations for both spins.

**Self-check.** The builder reports max |Y − Yᵀ| (≤ 1.8e-10). The Z-vector
makes it vanish over the nonredundant rotations; invariance makes it vanish
over the redundant ones.

**Code:**
- `OrbitalHessian::rohf` (`src/post_hf/orbital_hessian.{h,cpp}`). One real
  rotation of the common orbitals for both spins, packed
  [alpha virtual←occupied | open←closed]. It is ½ ∂²E/∂x∂x of E(C e^κ), the
  UHF operator's convention, with the full spin Focks in its Fock part. With
  no open shell and canonical orbitals it is the UHF operator on [x, x]. It
  has no (A − B) yet: `apply_pair` returns NaN.
- `solve_rohf_cphf` (`src/post_hf/uhf_response.{h,cpp}`): A z = −rhs by the
  UHF solve's preconditioned GMRES at 1e-10 (UHF's tolerance, not yet
  re-measured for ROHF).
- `build_romp2_gradient_intermediates` and `Gradient::compute_romp2_gradient`
  (`src/post_hf/mp2_gradient.{h,cpp}`). The UMP2 builder was split into its
  pair-density half (`ump2_pair_terms`) and its derivative-integral half
  (`ump2_density_gradient`), and both builders call them. The 15 UMP2
  gradient, geomopt and frequency cases are unchanged.
- The same builder takes a UHF reference too (UHF Z-vector, no singles). It
  then equals the UMP2 builder to 1.5e-11 Ha/Bohr. That is its check, and
  the route by which the UMP2 builder could later move onto it once it
  carries the frozen–active blocks.
- Dispatch: `run_gradient` (`src/hf_driver.cpp`) and `Opt::run_scf_gradient`
  (`src/opt/geomopt.cpp`). The latter serves optimization, the
  semi-numerical Hessian, tsopt and the IRC. Capabilities:
  `validate_method_support` (`src/scf/capabilities.cpp`) refuses only frozen
  core.

**Why the references are energy FDs.** PySCF has no ROMP2 gradient
(`romp2.ROMP2.nuc_grad_method` raises `NotImplementedError`). The gradient
references are fourth-order central FDs (h = 0.005 Å) of PySCF ROMP2
energies, so the gate is independent of Planck's energy. The fixtures are C1
(water⁺, CH3) because OH or C2v water⁺ leave too few independent components
to separate terms. The ROHF references are checked to be internally stable.

**Not** `mp.UMP2(rohf_mf)`: it converts the ROHF object to UHF with the
orbitals unchanged, so it neither semicanonicalizes nor adds the singles.
Its number is not ROMP2.

## Open

### 3. ROHF-CCSD

**Small systems: done (2026-12-30).** `solve_determinant_cc` accepts
f_ov ≠ 0 unchanged. It builds the full determinant Hamiltonian from `h1`
and `g2` and solves ⟨Φ_μ|e^{−T} H e^{T}|Φ₀⟩ = 0 exactly; orbital energies
enter only the MP2-like seed and the Jacobi preconditioner. So
`build_uhf_reference` takes ROHF as it is stored: the common orbitals in
both channels, ε_σ = diag(Cᵀ F_σ C). No semicanonicalization: the CCSD
energy is invariant to occupied–occupied and virtual–virtual rotations, and
off-diagonal f_oo, f_vv are in `h1`. `METHOD_SUPPORT` admits ROHF for
`uccsd` only, the route that always runs in determinant space; the duplicate
ROHF refusal in `run_post_hf` is gone. Limit: 16 spin orbitals and 10,000
determinants (`kMaxSpinOrbitals`, `kMaxDeterminants`).

Equal to PySCF 2.15.0 `cc.UCCSD(rohf_mf)` to every printed digit on OH and
NH2 / STO-3G (NH2 total within 1e-10 Eh; correlation energies identical),
`{oh,nh2}_rohf_uccsd_sto3g`, `tests/pyscf/rohf_uccsd_references.py`. B
/ STO-3G is no test: its UHF equals its ROHF. NH2 needs a SAD guess; from
H_core the ROHF converges 87 mEh higher.

**At size: open**, scoped in `docs/ROHF_CC_GENERATED_SCOPE.md`. The
generated UCC runtime already supplies f_ov; the dressed emit drops its
terms. No third reference type is needed.

### 4. ROHF-CCSD(T)

Open-shell (T) exists: the UHF (T) (`docs/CCSD_T_SCOPE.md`) is generated
per spin block. Semicanonical (T) needs the f_ov-dependent terms too:
generate with `canonical_fock=False`. That is the same generator change as
the tensor ROHF-CCSD in step 3.

## Not in this scope

ROHF stability (`docs/KS_STABILITY.md`), the static polarizability
(`rohf_polarizability`, `src/populations/polarizability.cpp`), the analytic
Hessian (`docs/ROHF_ANALYTIC_HESSIAN.md`) and SOSCF (`docs/SOSCF.md`) are done
on `OrbitalHessian::rohf`. ROHF PCM can build on it too; wiring it up is not
part of this scope. ROHF-CC gradients are out of scope too.
