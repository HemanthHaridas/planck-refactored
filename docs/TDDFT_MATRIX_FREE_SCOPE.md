# Scope: TDDFT without the nb⁴ tensors

Scoped 2027-01-01. Open Work section H, item 1. All steps are
built. One check is open: benzene has no PySCF reference yet (step 4). When the rest lands, rewrite this as the answer to "How does Planck solve TDDFT?" and fold
`docs/RS_TDDFT.md` into it. It replaces Finding 3 and step 3 of
`docs/RYDBERG_ORBITALS_SCOPE.md`, which were written before the (A − B)
operator existed.

## Short answer

- **The limit is memory.** `run_linear_response` (`src/dft/tddft.cpp`) stores
  the AO integral tensor, and a second one for a range-separated functional.
  Benzene / aug-cc-pVDZ / CAM-B3LYP needs 2 × 13.9 GB.
- **The operator exists.** `build_uks_orbital_hessian_pair_op`
  (`src/dft/ks_orbital_hessian.h`) returns (A + B)X and (A − B)Y for many
  vectors in one integral pass per kernel. It was built for the dynamic
  polarizability. It covers LDA, GGA, meta-GGA, global and range-separated
  hybrids, RKS and UKS, Cartesian and spherical, and RI-JK.
- **What is missing is the eigensolver:** one block subspace solver for TDA and
  Casida. Its small reduced problem is the problem `solve_response_problem`
  already solves, so that function stays and becomes the reduced solver.
- **The next memory limit is the grid.** Benzene's AO values and gradients take
  about 2.6 GB on the default grid, so the benzene case should run on
  `grid normal` on the 8 GB laptop (Measurements).
- **Three changes made it fast.** An antisymmetric density, which (A − B) needs,
  sent the whole integral pass down a slow path, 97 % of the work on water /
  aug-cc-pVTZ (Finding 2). A closed shell built its exchange twice. And the
  trial densities were separate matrices, so every one was a cache miss. Together
  they cut that run from 108 s to 7 s.
- **The dense builder is deleted,** not kept beside the new one. In a
  small excitation space the new solver spans the whole space and is exact.
- **Size:** about 250–350 new lines, about 350 deleted, one new unit test and
  about ten regression cases.

## What Planck does today

| Step | Cost | Replaced by |
|---|---|---|
| AO tensor (Coulomb) | nb⁴ | direct passes inside the operator |
| AO tensor (erfc), range-separated only | nb⁴ | the same |
| MO transforms, two per J block and two per exchange term | o²v² each | nothing |
| f_xc on every occupied–virtual pair | o·v trial densities on the grid | f_xc on the trial vectors only |
| A and B, then full diagonalization | (o·v)² memory, (o·v)³ time | subspace of a few hundred vectors at most |

For benzene / aug-cc-pVDZ (192 spherical functions, 204 Cartesian; o = 21,
v = 171) the excitation space has 3,591 dimensions. A and B are 0.10 GB each,
which is acceptable. The two tensors are what does not fit.

## Finding 1: TDA and Casida are one solver

Keep an orthonormal basis V of trial vectors, with P = (A + B)V and
M = (A − B)V cached. One operator call, `pair(V_new, V_new)`, extends both.
The reduced matrices are

    M⁺ = Vᵀ P,     M⁻ = Vᵀ M.

| | TDA | Casida |
|---|---|---|
| Reduced problem | ½(M⁺ + M⁻) c = ω c | M⁻^½ M⁺ M⁻^½ f = ω² f |
| Vectors | X = V c, Y = 0 | X + Y = V(x + y), X − Y = V(x − y) |
| Residual | ½(P + M)c − ωX | r_X = AX + BY − ωX, r_Y = BX + AY + ωY |
| Correction | r / (Δ − ω) | r_X / (Δ − ω) and r_Y / (Δ + ω) |
| New vectors per root | 1 | up to 2 |

Δ is the orbital-energy gap. Both reduced problems are what
`solve_response_problem(A, B, method, nroots)` solves for the full matrices,
with A = ½(M⁺ + M⁻) and B = ½(M⁺ − M⁻). It already normalizes X² − Y² = 1, and
V is orthonormal, so the norm carries over. Casida needs no square root of the
full (A − B), which is why it costs no more design than TDA. Build them
together.

**Solver rules**
- **Start vectors:** unit vectors on the lowest gaps, at least
  n plus 4 to 8 guard roots, plus every gap within 1e-3 Ha of the last. The
  guards are followed to a residual of 1e-3, not only solved for: in a two-irrep
  test, dropping them gave a lowest root 1 eV too high. A subspace that starts inside some irreps never leaves them, so a low root of an
  absent irrep would be missed without an error. PySCF applies the same 1e-3
  degeneracy rule.
- **Small spaces:** if the dimension is at most 8 times the tracked roots, start
  with V = I. The result is then the exact dense one after a single pass.
- **Convergence:** residual norm ≤ 1e-6 for each requested root. The energy
  error is second order in the residual and the oscillator strength first order.
- **Restart:** collapse to the current X and Y when the limit (30 vectors per
  tracked root) is reached, and orthonormalize twice. P and M are rotated with
  V, so a restart costs no operator call.
- **Failure:** an unconverged root is an error that gives the residual, as in
  the GMRES solvers. No unconverged energy reaches the report or the JSON. A
  NaN from the operator, its failure signal, is an error by name.

**Packing.** The dense code orders amplitudes (i, a) with i slowest. The
operator orders them with a slowest (`RotationBlock`). Convert once, when the
eigenvectors come back. Water has o ≠ v, so a mix-up shows in the
oscillator strengths and dominant configurations even where energies agree.

**RKS spin.** The pair operator acts on stacked α and β. On [x, x] its α half is
the singlet A ± B, and on [x, −x] the triplet. `analyze_rks_stability` already
uses this mapping. Put it in one helper that both call.

## Finding 2: antisymmetric densities took the slow Fock path (fixed)

`fused_fock_build` (`src/integrals/fused_fock.h`) has a fast dense traversal
that digests whole shell blocks. It was used only if every density in the pass
was symmetric to 1e-10. (A − B) needs K of D = M − Mᵀ, and one such channel sent
the entire batch, J and the (A + B) exchange included, to the per-component
loop. Results were right
either way; only speed was affected.

**It was where the time went** (measured 2027-01-01, after step 2). In water /
aug-cc-pVTZ CAM-B3LYP Casida, 97 % of the sampled working time is the
per-component loop itself. The integrals and the grid are the rest. Each
product costs 1.32 s, in batches of about ten. A stability product, symmetric
and alone in its pass, costs 0.29 s. The SCF alone suggested a small gain
(1.11–1.22×, `docs/ERI_SHELL_QUARTET_FOCK_BUILD.md`), but it digests one
density, and a TDDFT pass digests tens.

The dense traversal makes four exchange writes per integral and finishes with
G = ½(W + Wᵀ), where W is the sum of the writes. The other half of the 8-fold
orbit is the bra–ket swap. For a symmetric density it gives the transpose of
the first four writes, and for an antisymmetric one minus the transpose, since
D_db = −D_bd. So

    K[D] = ½(W + s Wᵀ),     s = +1 symmetric, −1 antisymmetric.

Two of the four writes also go to the transposed element: (d, b) and (d, a)
instead of (b, d) and (a, d). That is free for a symmetric density and needs the
same factor s for an antisymmetric one. So each channel carries its parity s,
used in those two writes and in the final merge, and the dense test becomes
"every density is symmetric or antisymmetric". A channel that has a Coulomb term
must still be symmetric. The derivative Fock builds already carry such a parity
(`docs/ANALYTIC_DYNAMIC_RAMAN.md`).

The symmetry skeleton needs densities that carry the molecule's full symmetry.
Trial vectors usually do not, so with `use_symm` on the pass replicates
instead, also on the per-component loop. TDDFT should therefore pass
`sym_ops = nullptr`: the plain dense pass visits more integrals but digests them
faster. Confirm that with one timing in step 2.

**Not worth doing:** one K of the non-symmetric M, split afterwards into both
halves. It halves the channels but doubles the writes per channel.

## Finding 3: what the gates do not test today

- **Almost every TDDFT fixture is smaller than one subspace.** Water / STO-3G
  has 10 excitations and spherical 6-31G\* has 65. They take the V = I path or
  nearly fill the space, so they check the operator and not the iteration. The iteration needs
  its own unit test and a diffuse-basis case.
- **Root order across irreps.** Compare the lowest n roots for every n from 1
  to 10, not one n.
- **Degenerate roots** (benzene E₁ᵤ) have arbitrary orientation. Compare the sum
  of their oscillator strengths, not each one.

## Measurements

2027-01-01, laptop, CAM-B3LYP, spherical aug-cc-pVDZ, default grid, 4 threads,
binaries built earlier the same day.

**Water (41 functions, 180 excitations)**

| Run | Time | Peak memory |
|---|---|---|
| SCF | 0.5 s | 0.28 GB |
| SCF + static polarizability, (A + B) only | 1.4 s | 0.31 GB |
| SCF + dynamic polarizability, 1064 nm, both halves | 2.3 s | 0.31 GB |
| SCF + dense Casida, 4 roots | 5.9 s (one run) | 0.94 GB |

- **The dense roots equal PySCF's** on the same grid to 4e-7 eV and the
  oscillator strengths to 1e-6, for all four roots. So the response terms are
  right in a diffuse basis, and the dense solver is a sound reference for step 2.
- **Stability takes 27 operator products at 0.026 s each,** one vector at a time.
- **The slow path costs at most about 2× here:** 1.8 s against 0.9 s for the
  response part. That includes the dynamic solve having twice the unknowns, and
  neither iteration count is logged.
- **Expected number of passes:** PySCF took 10 for TDA and 17 for Casida
  (residual 1e-6, 4 roots). That used 152 and 180 vectors, so a 180-dimensional
  space is nearly exhausted. This case tests convergence, not savings.

**Benzene (192 functions, 3,591 excitations)**

- An SCF iteration takes 4.5 s, and the process held 2.8 GB during the SCF.
- **The operator was not timed.** The laptop started paging during the stability
  run, and the run was stopped.

Memory estimate for benzene on the default grid (399,108 points):

| Part | Size |
|---|---|
| AO values and gradients, screening ignored | 2.6 GB |
| f_xc, per trial vector (both spins) | 26 MB |
| Fock partial sums, at the usual cap | 0.25 GB |
| V, P and M, 200 vectors | 17 MB |

Ten roots can ask for 20 or more vectors in one pass, so the f_xc arrays alone
can reach 0.5 GB. That is why step 2 limits the vectors per call. `grid normal`
has 143,556 points, which cuts the AO arrays to 0.9 GB and each vector to 9 MB.

**After step 2 (same laptop, 4 threads, water CAM-B3LYP Casida, 4 roots)**

| Basis | Excitations | Iterations | Products | Solve | Peak memory |
|---|---|---|---|---|---|
| aug-cc-pVDZ | 180 | 7 | 78 | 4.0 → 2.4 → 1.9 → 1.3 s | 0.43 GB (dense: 0.94 GB) |
| aug-cc-pVTZ | 435 | 8 | 82 | 108 → 51 → 28 → 7.2 s | 0.85 GB |

The roots are unchanged to every printed digit in aug-cc-pVDZ. PySCF used 180
vectors there. The times are after step 2, with the dense path for
antisymmetric densities, with tied spins, and with interleaved channels (step 5).

**Benzene / aug-cc-pVDZ, CAM-B3LYP Casida, 10 roots, `grid normal`, 4 threads**

| | Before interleaving | After |
|---|---|---|
| Solve: 9 iterations, 222 products | 967 s | 134 s |
| Whole run | 17.6 min | 3.7 min |
| Peak memory | 1.8 GB | 2.3 GB |

The roots agree between the two to 7e-15 Ha. The bright E₁ᵤ pair is at 0.257738
and 0.257739 Ha, with strength 0.6171 each. The dense solver would have needed
28 GB.

## Behaviour

1. **Unstable references** (decided 2027-01-01: warn, do not stop). If (A + B)
   has a negative eigenvalue, ω² is negative. The dense code drops such roots
   silently. Keep dropping them, and add a warning that names the instability
   and `stability_check`. The dense
   test that (A − B) is positive definite becomes one-sided: a negative value in
   the subspace proves the problem, but its absence proves nothing.
2. **RI-JK.** `validate_functional_support` refuses TDDFT with `scf_ri_jk`
   because the dense solver would mix a fitted reference with exact integrals.
   The operator uses the fitted J and K, so the refusal can go (step 4).
3. **No new keyword.** The solver choice is not exposed. Add a tolerance option
   when someone needs one.

## Steps

**1. The solver** (`src/dft/response_eigensolver.{h,cpp}`) — done 2027-01-01
- Input: the pair action, the gaps, the method and the root count. Output:
  the `ResponseEigenpair` list, iterations and residuals. It knows nothing of
  DFT.
- `solve_response_problem` moves there as the reduced solver.
- Unit test `planck-response-eigensolver`: random A and B of dimension 400
  with A ± B positive definite, TDA and Casida, against the full
  `solve_response_problem`, with the limit set low enough to force a restart.
  Also a block-diagonal case (two irreps, lowest root in the one with the larger
  gaps), degenerate pairs, 20 equal gaps, an unstable reference, a
  non-converging run and a NaN action. Roots equal the full solve to 1e-10 Ha
  for n = 1–10. Five broken copies of the solver each fail the test.
- Ten roots of 400 took 11 passes: 169 vectors for TDA, 312 for Casida.

**2. Route TDDFT through it** (`tddft.cpp`, `ks_response.{h,cpp}`) — done 2027-01-01
- Export `build_spin_conserving_ks_hessian` from `ks_response.cpp`, and the
  singlet/triplet helper of Finding 1.
- Keep everything after the solve as it is: dipoles, strengths, configurations,
  report and JSON.
- Limit the trial vectors per operator call. f_xc holds both spins' density and
  gradient on the whole grid for each vector.
- With both paths in the tree for this step only, compare them on every TDDFT
  case: energies to 1e-8 Ha, oscillator strengths to 1e-6, the same dominant
  configurations. Cover RKS singlet and triplet, UKS, TDA and Casida, n = 1–10.
- Result: 72 comparisons on all 21 accepted inputs, each over n = 1–10. Energies
  agree to 4.2e-13 Ha, nondegenerate vectors to 1.6e-13, no root missed.
- `h2_stretched_rks_tddft_unstable_631g` gates the warning and the dropped root
  against PySCF.

**3. Delete the dense path** — done 2027-01-01
- The A and B builder, both f_xc block builders, `transition_density_matrix`,
  `tddft_exchange.h` and `planck-tddft-exchange`.
- The B-index error that test pins cannot recur, because no code indexes B. The
  hybrid Casida cases against PySCF still detect wrong exchange.
- Mutation check, done: with the sign of the (A − B) exchange flipped, the hybrid
  Casida cases fail and the PBE ones pass. It showed that
  `water_triplet_uks_tddft_b3lyp_sto3g` checked no excitation energy; it is now
  pinned to PySCF.
- One case matches the `TDDFT / Dense Solve` log line; move it to the JSON or
  the new label.

**4. New cases, and RI-JK** — done 2027-01-01, except benzene's reference

| Case | Checks | Reference |
|---|---|---|
| water / aug-cc-pVDZ CAM-B3LYP, Casida and TDA | iteration in a diffuse basis (180 excitations) | PySCF, same grid |
| water / aug-cc-pVDZ ωB97X, triplet | triplet, full-range exchange | PySCF |
| water⁺ / aug-cc-pVDZ B3LYP, UKS | two spins, o_α ≠ o_β | PySCF |
| benzene / aug-cc-pVDZ CAM-B3LYP, 10 roots, `grid normal` | the case that cannot run today; degeneracy | PySCF |
| water with `use_symm` on and off | no missed irrep | equal to each other |
| water / 6-31G\* B3LYP and CAM-B3LYP with `scf_ri_jk` | the lifted refusal | PySCF `density_fit` |
| a small case at 1 and 4 threads, and `planck-mpi` at 2 and 3 ranks | same results | serial run |

References come from a script in `tests/pyscf/` that reads Planck's own basis
files and uses the matching PySCF grid: level 5 for the default, level 3 for
`grid normal`.

- All seven water cases agree with PySCF to 1.1e-9 Ha and 5e-7 in the oscillator
  strength. TDDFT with RI-JK is among them, so the refusal is gone.
- **Benzene is not in the suite.** It takes 3.7 minutes, and PySCF has not
  confirmed it: on the 8 GB laptop PySCF pushed the machine into swap and was
  stopped. Run
  `tests/pyscf/tddft_references.py` on its input on a larger machine, then pin it.

**5. Speed** — done 2027-01-01
- *Dense digestion for antisymmetric channels* (`fused_fock.h`): the per-channel
  parity of Finding 2. `tests/fock_accumulate.cpp` compares the batch with single
  exchange builds, which still take the per-component loop, for Coulomb and erfc
  kernels. Symmetric-density builds stay bitwise unchanged.
- *Tied spins for a closed shell* (`build_uks_orbital_hessian_spin_pair_op`): the
  β exchange and density of an RKS reference equal the α ones up to a sign, so
  only α is built, and the triplet skips the Coulomb term. TDDFT, RKS stability
  and the RKS polarizability use it. Stability gains nothing from it (0.29 s per
  product before and after): its Davidson applies one vector at a time, so the
  integrals dominate. Batching it would help more.
- *Interleaved channels* (`fused_fock.h`): a batch stores element (r, c) of every
  density, and of every output, side by side. Benzene showed why. Its first run
  took 967 s for 222 products. 90 % of the working time was the digestion loop
  and 9 % the integrals, because 36 channels are 24 MB of separate matrices and
  each integral touched all of them. A stand-alone loop, time per integral and
  channel:

  | Channels | Separate matrices | Interleaved |
  |---|---|---|
  | 2 | 1.6 ns | 2.0 ns |
  | 4 | 1.4 ns | 1.0 ns |
  | 16 | 11.6 ns | 0.9 ns |
  | 72 | 14.6 ns | 0.6 ns |

  The batch may also use 512 MB of partial sums instead of 256, for more bins:
  threads were idle 20 % of the time. Builds with one density do not use this
  route and are unchanged.

## Risks

| Risk | Sign | Answer |
|---|---|---|
| A root is missed | fewer or shifted roots against PySCF | guard roots, the degeneracy rule, the n = 1–10 comparison |
| Screening is too loose in a diffuse basis | residuals stop above 1e-6 | tighten `tol_eri` for the response and measure; do not loosen the residual |
| Near-dependent trial vectors | reduced (A − B) not positive | orthonormalize twice and drop vectors below 1e-8 |
| Thread-dependent output | the 1- and 4-thread case differs | fixed-order sums already hold in both passes; keep the solver's own algebra free of reductions |
| Degenerate roots rotate between machines | dominant configurations change | compare sums, never one partner |

## Not in this scope

- **A τ-, VV10- or PT2-related extension.** τ-dependent meta-GGAs work already.
  VV10 (section H, item 3) and double hybrids stay refused.
- **PCM,** which needs the orbital-Hessian term of section F. Once that term is
  in the operator, TDDFT gets it from there.
- **Excited-state gradients,** natural transition orbitals, and spin-flip or
  damped response.
- **The stability Davidson.** It solves a single symmetric problem and works
  one vector at a time. It could move onto the new solver later; that is not
  needed here.

## Done when

- benzene / aug-cc-pVDZ / CAM-B3LYP Casida runs on the 8 GB laptop without
  paging and equals PySCF on the same grid;
- every existing TDDFT pin holds without being changed;
- the dense builder and both nb⁴ tensors are gone from `tddft.cpp`;
- Open Work section H loses items 1 and 2, and `Completion.md` gains the entry.
