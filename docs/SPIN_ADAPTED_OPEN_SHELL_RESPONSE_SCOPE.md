# What would a spin-adapted open-shell response be, and does Planck need one?

A research investigation, scoped and answered 2026-12-28. It decided what
happened to the refusal of dynamic ROHF response
(`docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md` Part B): the refusal was lifted and
the common-orbital response built, and no spin-adapted response is
recommended. (The file keeps its `_SCOPE` name until the pending doc renames,
Open Work §11.)

## Answer

| Question | Answer |
|---|---|
| Q1. Is the common-orbital ROHF response spin-pure, and single-CSF MCSCF linear response? | **Yes on both.** It reaches one of the two spin couplings of each closed→virtual excitation. |
| Q2. Is there an outside reference for it? | **Yes.** Hettema and Wormer (1990) published it with numbers; Planck reproduces their static α, and an independent prototype their dynamic Cauchy moments. |
| Q3. What does a spin-adapted response add, and how much does it change α(ω)? | **Nothing that belongs to an ROHF response.** The E_pq response is the whole time-dependent ROHF model; its static limit is exactly the ROHF energy's second derivative. The second coupling is not a stationary direction of the ROHF determinant, so adding it means a different reference, not a better ROHF response. The one standard response with both couplings, TD-UHF, differs from it by what UHF's spin contamination does: 0.3–0.5 % (water⁺, CH3), 6–8 % (O2), 18 % (NO2), 30 % (CN), static. |
| Q4. Which one fits Planck? | **The E_pq response, built** (Part B, 2026-12-28). A spin-adapted response is not recommended; a spin-clean excited-state treatment would be multireference (CASSCF response), a separate project. |

The refusal had two reasons; neither held. The response is spin-pure (Q1),
and it has a published, reproduced reference (Q2). Its incompleteness is a
property of the ROHF wavefunction, not of its response (Q3).

## Background

Planck's ROHF response (static α, stability, the analytic Hessian, SOSCF, and
since Part B the dynamic α) rotates the common orbitals with one generator for
both spins, the spin-free κ̂ = Σ κ_pq E_pq, E_pq = Σσ a†_pσ a_qσ, over the
closed→open, closed→virtual and open→virtual blocks (`OrbitalHessian::rohf`).
E_pq commutes with S² and S_z, so every state it reaches from the high-spin
determinant has the reference's S. A closed→virtual excitation from an open
shell has two spin couplings; E_ai|0⟩ is one fixed combination of them, and
the other needs the open shell recoupled, outside the span of single E_pq.

## Q1. Spin purity and single-CSF MCSCF linear response

**Yes on both.** Computed exactly in the full determinant space of the C1
water cation / STO-3G (7 orbitals, 5 α and 4 β electrons, 735 determinants;
`tests/pyscf/rohf_response_q1.py`). The response matrices are built from
commutators in that space, A = ⟨0|[O⁺,[H,O]]|0⟩, B = ⟨0|[O⁺,[H,O⁺]]|0⟩,
D = ⟨0|[O⁺,O]|0⟩ with O = E_pq: single-CSF MCSCF linear response,
independent of any orbital-space algebra.

| Check | Result |
|---|---|
| ⟨S²⟩ of E_pq\|ROHF⟩, all 14 common-orbital rotations | 0.75 to 1.1e-16: spin-pure |
| α-only or β-only a⁺a, closed→virtual | 1.75: half doublet, half quartet (the UHF-type response, contaminated) |
| α-only open→virtual, β-only closed→open | 0.75: on a high-spin reference only one spin can make these, so they coincide with E_pq |
| Doublets of one closed→virtual excitation i→a | the two singles hold 1 doublet (S² eigenvalues 0.75, 2.75); with the open-shell recoupled determinant, 2 (0.75, 0.75, 3.75) |
| Metric ⟨0\|[O_k⁺, O_k]\|0⟩ | 2 closed→virtual, 1 closed→open, 1 open→virtual, zero off the diagonal |
| Static α against finite fields of PySCF's ROHF | iso 2.48873964 against 2.48873968; max element 1.3e-7, the finite fields' noise |
| The same construction on closed-shell water, against `pyscf-properties` RHF | static 5.6e-12, 532 nm 3.4e-11 |

On this fixture the lowest poles are 0.08413, 0.28641 and 0.65693 Eh, and iso
α(ω) is 2.48874 static, 2.51173 at 2000 nm, 2.58904 at 1064 nm and −5.23941
at 532 nm (just above the first pole). The literature agrees: Olsen and
Jørgensen's MCSCF response keeps only the orbital rotations for a single
configuration, and Hettema and Wormer derive their half-open-shell TDCHF
exactly that way (Q2).

## Q2. An outside reference

**Yes:** H. Hettema and P. E. S. Wormer, J. Chem. Phys. 93, 3389 (1990),
"Frequency-dependent polarizabilities and van der Waals coefficients of
half-open-shell systems in the time-dependent coupled Hartree–Fock
approximation". Read in full, with the paper it specializes, J. Olsen and
P. Jørgensen, J. Chem. Phys. 82, 3235 (1985).

### What the paper is

- **Planck's response.** A high-spin reference ("all degenerate orbitals in
  the open shell are singly occupied by electrons with parallel spin") on
  common orbitals, derived by specializing the MCSCF response of Dalgaard and
  of Olsen–Jørgensen "to the case of a single configuration". The rotations
  are the spin-free E_ij over the closed–open, closed–virtual and open–virtual
  blocks. Their Appendix proves the other blocks redundant for a half-open
  shell (det(U_o) is a phase); for a general open shell, such as the low-spin
  CSFs of CSF-ROHF, the open–open rotations are not.
- **The metric.** S_ij;kl = δ_jl δ_ik (n_i − n_j) (their Eq. 21): 1
  closed–open, 2 closed–virtual, 1 open–virtual, as Q1 measured. Their D
  vanishes, and (A + B) − ω² S(A − B)⁻¹S (Eqs. 23–24) is Part B's pair system
  with W eliminated. Table I gives every A and B element.
- **One caution.** They find one B element (B^{vc,vo}) with a factor −1 where
  Matsen and Nelin had −3/2. Independent derivations of these elements have
  disagreed, so operator-level gates stay alongside this property-level one.
- **Olsen–Jørgensen** gives the frame: E[2] = [[A, B], [B*, A*]],
  S[2] = [[Σ, Δ], [−Δ*, −Σ*]], ⟨⟨A; B⟩⟩_ω = −A[1](E[2] − ωS[2])⁻¹B[1]
  (Eqs. 5.61–5.66, 6.7–6.9). The ω → 0 limit is the time-independent
  variational result (§V E).

Its numbers are isotropic Cauchy moments, α(ω) = Σ_k ω^{2k} S(−2k−2)
(their Eq. 27), a.u.:

| | E(SCF) | S(−2) (static α) | S(−4) | S(−6) |
|---|---|---|---|---|
| NH X³Σ⁻ | −54.9776146 | 9.3655 | 63.0802 | 2013.1605 |
| OH⁺ X³Σ⁻ | −75.0013839 | 3.7501 | 15.7516 | 613.6720 |
| N ⁴S, basis 1 | −54.4008112 | 7.08114 | 26.3474 | 150.242 |

Their Table III footnote calls these "traces", but S(−2) is the isotropic
value: H gives 4.49879 = 9/2, and OH⁺'s 3.7501 sits beside α_zz = 4.488 in
the text. CN is not reproducible: its contraction coefficients are not given.

### Their basis, rebuilt

`basis-sets/hettema-wormer-1990`, generated and documented by
`tests/pyscf/hettema_wormer_references.py`. Uncontracted:
- N and O (13s8p): H. Partridge, NASA TM-101044 (1989), Tables LXIV (N ⁴S)
  and LXX (O ³P), read from the scanned PDF on NTRS (19890016686). The Basis
  Set Exchange's Partridge sets start at (14s9p).
- H (10s): H. Partridge, NASA TM-89449 (1987), Table LXIV (NTRS 19870013044).
- Polarization: their Table II.
- **Spherical.** With Cartesian d the N atom gives −54.4008209 against their
  −54.4008112, and NH misses by 2e-5; CN's "104 orbitals" also counts
  spherical.
- Transcription checked on the atoms: N (13s8p) −54.40081121 (Partridge
  −54.400811), H (10s) −0.49999933 (as printed). O cannot be checked on the
  atom (a single-determinant O ³P relaxes non-spherically, 2e-3 below
  Partridge's symmetry-equivalenced energy); OH⁺'s SCF energy checks it.

### Static: Planck reproduces it

Cases `{nh,ohp,n_atom}_rohf_polarizability_hettema_wormer`. The finite field
is a five-point central difference (h = 2e-3) of PySCF 2.15.0's ROHF dipole on
the same GBS file; Planck agrees with it to ≤ 7.7e-7 per component.

| | Planck E(SCF) | − paper | Planck iso α | PySCF finite field | − paper S(−2) |
|---|---|---|---|---|---|
| NH | −54.9776150494 | −4.5e-7 | 9.36550264 | 9.36550187 | within its 5 digits |
| OH⁺ | −75.0013843576 | −4.6e-7 | 3.75018155 | 3.75018158 | +8.2e-5 |
| N | −54.4008112060 | −6e-9 | 7.08115639 | 7.08115623 | +1.6e-5 |

### Dynamic: the prototype reproduces it

`tests/pyscf/rohf_dynamic_response_prototype.py`, an orbital-space,
matrix-free implementation on PySCF integrals, independent of Planck's code
and of Q1's determinant space.
- **Parametrization:** C → C e^{K + iL}, K real antisymmetric, L real
  symmetric, over the three blocks. To second order the quasienergy is
  ½ K·H_KK·K + ½ L·H_LL·L + F b·K − Σ_k m_k (K_k L̇_k − L_k K̇_k),
  m_k = n_p − n_q; its Euler–Lagrange equations give
  α(ω) = b·[H_KK − 4ω² M H_LL⁻¹ M]⁻¹·b and S(−2k−2) = b·(G⁻¹Q)^k G⁻¹·b,
  G = H_KK, Q = 4 M H_LL⁻¹ M.
- **Operators:** Hessian-vector products along real and imaginary
  common-orbital rotations (one J/K per vector and spin; the imaginary
  rotations' densities are antisymmetric, so exchange only). Preconditioned
  CG for the moments; GMRES on the symmetric pair system for α(ω), which is
  indefinite above the first pole.
- **Checks before the paper:** closed-shell water / STO-3G equals
  `pyscf-properties` RHF α(ω) to 1.3e-10 (static and 532 nm); the C1 water
  cation / STO-3G equals Q1's determinant-space response to ≤ 2e-10 at 0, 2000,
  1064 and 532 nm, with the same poles; matrix-free equals explicit Hessians
  to 1e-8 in α and 6e-11 in the moments.

| | S(−4) prototype | paper | rel. | S(−6) prototype | paper | rel. |
|---|---|---|---|---|---|---|
| NH | 63.081914 | 63.0802 | +2.7e-5 | 2013.2916 | 2013.1605 | +6.5e-5 |
| OH⁺ | 15.752712 | 15.7516 | +7.1e-5 | 613.7605 | 613.6720 | +1.4e-4 |
| N | 26.347693 | 26.3474 | +1.1e-5 | 150.24413 | 150.242 | +1.4e-5 |

All three fixtures take 32 s. A wrong metric (M = 1) leaves NH's static S(−2)
unchanged but moves S(−4) by −18 % and S(−6) by −4 %: the agreement is three
to four orders of magnitude tighter than the error a wrong metric or (A − B)
makes.

**The residuals are the paper's.** Planck, the finite field and the prototype
agree; the paper sits slightly off, the same sign everywhere, growing with the
moment's order. NH's −4.5e-7 Eh is inside the rounding of its 1e-4 Bohr
coordinates (dE/dr = 0.0155 Ha/Bohr); OH⁺'s −4.6e-7 is not (dE/dr = 1.2e-3).
N's α moves 2e-4 per 1 % change of its most diffuse d exponent; their
exponents step by 3 from an optimized largest one, and 0.899 printed as 0.9
would explain N's static residual. Plausible, not proven.

### Planck's dynamic α against it

Planck's ROHF α(ω) (Part B) equals the prototype to every printed digit on
NH, OH⁺ and N at ω = 0.05 (`*_rohf_alpha_911nm_hettema_wormer`), and the
prototype equals the paper's moments, so the chain closes on the paper.

### Other routes, checked

- **Psi4 1.11** (conda env `psi4`): ROHF energies match Planck's to 9e-9
  (water cation / 6-31G). TDSCF refuses ROHF ("the base HF wavefunction cannot
  construct Hx products"); TD-UHF runs, but needs `save_jk True` (UHF
  segfaults without it) and stops on OH, whose real UHF is unstable to complex
  orbitals. Not a reference for this response.
- **DALTON** (as recalled, ROHF response through its MCSCF response code): not
  needed; it would add a program-based reference at any basis.
- **Not a reference:** M. Song et al., J. Chem. Theory Comput. 22, 5523
  (2026), CSF-ROHF in OpenMolcas. Its "dynamic" is dynamic correlation (a
  PT2-corrected single-CSF orbital optimization); it has no response. It does
  show that low-spin CSF references make the open–open rotations
  nonredundant.

## Q3. What the second spin coupling adds, and how much it changes α(ω)

`tests/pyscf/rohf_spin_adaptation_q3.py`.

### The E_pq response is the whole time-dependent ROHF model

The prototype's derivation (Q2) is the time-dependent variational principle
applied to the ROHF manifold itself: every common-orbital determinant
C e^{K + iL}. So the E_pq response is not a truncation of some fuller ROHF
response; it is the linear response of the ROHF model, and its static limit
is the ROHF energy's second derivative in the field, which the finite-field
gates confirm (Q1, Q2). The second coupling lies outside that manifold: it
belongs to a different wavefunction.

### The ROHF determinant is not stationary along it

In the water cation's determinant space, the doublet X_ia orthogonal to
E_ai|ROHF⟩ (the second coupling of i→a) couples to the reference at first
order:

| | Value |
|---|---|
| Brillouin, max \|⟨E_ai 0\|H\|0⟩\| over the 8 closed→virtual pairs | 2.1e-11 (stationary) |
| Second coupling, max \|⟨X_ia\|H\|0⟩\| | 0.069 Eh |
| Second-order energy lowering along all X_ia | −4.1 mEh |

A linear response that added X to the E_pq operators would be built at a
point that is not stationary in its own parameter space: its first-order
equations would carry a field-free term, and its static limit would no longer
be a derivative of the ROHF energy. Spin-adapted open-shell methods therefore
change the reference or the level of theory. As recalled (not read here),
XCIS reaches the second coupling through doubly substituted determinants at
the CIS level, and X-TDDFT through a spin-flip-based correction for
excitation energies; neither defines an ROHF α(ω).

### How much the models differ

The standard response that contains both couplings is TD-UHF, on a
spin-contaminated reference. Water cation / STO-3G, against the exact (FCI
sum-over-states) α:

| iso α / a.u. | E_pq (ROHF) | TD-UHF | exact (FCI) |
|---|---|---|---|
| static | 2.488740 | 2.474046 | 2.511501 |
| 2000 nm | 2.511731 | 2.494712 | 2.531236 |
| 1064 nm | 2.589036 | 2.562234 | 2.594520 |

E_pq is closer to exact (−0.9 % static against −1.5 %); the remaining error is
correlation, which neither model has.

The five open-shell fixtures / 6-31G (Planck's GBS), every UHF and ROHF
followed to a (real, internal) stable solution first:

| Fixture | UHF ⟨S²⟩ | lowest poles E_pq / Eh | lowest poles TD-UHF / Eh | static α E_pq | static α TD-UHF | rel. |
|---|---|---|---|---|---|---|
| water⁺ (²A) | 0.7554 | 0.0734, 0.2512 | 0.0757, 0.2577 | 3.30960 | 3.29941 | −0.3 % |
| CH3 | 0.7588 | 0.2523, 0.2863 | 0.2584, 0.2920 | 9.60728 | 9.56349 | −0.5 % |
| CN (²Σ⁺) | 1.2618 | 0.0630 (×2), 0.2177 | 0.1827 (×2), 0.2304 | 13.91259 | 9.72164 | −30 % |
| NO2 (²A1) | 1.0370 | 0.0847, 0.0917 | 0.0670, 0.0986 | 12.67074 | 14.96406 | +18 % |
| O2 (³Σg⁻) | 2.0334 | 0 (see below), 0.0546, 0.1248 | 0.0707 (×2), 0.0849 | 6.81964 | 7.24698 | +6 % |

- Where UHF is nearly spin-pure (water⁺, CH3) the two agree to ≤ 0.5 % in α at
  every frequency away from the poles (CH3: 0.47–0.48 % at 0, 532 and 355 nm),
  and their poles to 2–3 %.
- Where UHF is contaminated, they part: CN by 30 % in the static α, with the
  lowest pole at 0.063 Eh (E_pq) against 0.183 Eh (TD-UHF). The A²Π ← X²Σ⁺
  excitation of CN is about 0.042 Eh (as recalled), so E_pq's pole is the
  closer one. The difference tracks ⟨S²⟩, not the second coupling.
- At 532 and 355 nm both models have poles below the frequency for water⁺,
  CN and NO2, so their α there compares pole positions, not polarizabilities.
- O2's first ROHF (core guess) was unstable; the followed solution
  (−149.52886 Eh, cylindrical: ⟨x²⟩ − ⟨y²⟩ = 4e-15) has one zero eigenvalue
  of (A + B) (−6e-10), a zero pole, decoupled from the field (|b·v| ≈ 1e-14),
  so α is unaffected. (A − B) is positive definite (lowest 0.020).

**So:** the second coupling would change the excited-state spectrum, but no
ROHF-based response can carry it while staying the response of the ROHF
energy, and the alternative that has it, TD-UHF, is worse exactly when the
two differ, because its reference is contaminated.

## Q4. Recommendation

- **Keep the E_pq response** as Planck's ROHF α(ω) (built, Part B): spin-pure,
  the full response of the ROHF model, gated against a published reference
  and three independent constructions.
- **Do not build a spin-adapted ROHF response.** There is no consistent one
  for α(ω) at the ROHF level (Q3), and for the cases where UHF and ROHF
  differ, the E_pq response is the better of the two.
- **UHF stays available** with its standard response; for nearly spin-pure
  open shells the two agree to ≤ 0.5 %.
- **Spin-clean excited states** (both couplings, correlated) would be
  multireference: CASSCF linear response on Planck's existing CI response
  (`src/post_hf/casscf/`; a high-spin CAS(n_open, n_open) reference is the
  ROHF determinant). A separate project, with no current consumer.
- **ROHF excitation energies** as a feature: the E_pq poles are available,
  but their single coupling should be stated if they are ever offered.

## Literature not read

X-TDDFT (Li and Liu), XCIS (Maurice and Head-Gordon), spin-flip and MRSF
TDDFT, and DALTON's ROHF response are cited above as recalled. None is needed
for the answer: they define excitation energies or a different reference, not
an ROHF α(ω).

## Files

- `tests/pyscf/rohf_response_q1.py`: Q1, the determinant-space response.
- `tests/pyscf/hettema_wormer_references.py`: the basis (`--write-basis`)
  and the static finite-field references.
- `tests/pyscf/rohf_dynamic_response_prototype.py`: the matrix-free dynamic
  response, its three checks, and (`--references`) the values the Part B
  cases pin.
- `tests/pyscf/rohf_spin_adaptation_q3.py`: Q3.
- `basis-sets/hettema-wormer-1990`; the inputs and cases
  `*_rohf_polarizability_hettema_wormer`, `*_rohf_alpha_*`.
