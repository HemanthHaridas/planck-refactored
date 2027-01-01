# How should ccgen generate the Λ (left-hand) CC equations, and what do they unlock?

Status lives in `vault/Status/Open Work.md`. Split out of
`docs/CCSDT_Q_SCOPE.md` (its step 4).

## Answer

Differentiate the CC Lagrangian built from the T equations the diagram
engine already produces. No new projection machinery is needed, and one
generator gives Λ and the unrelaxed densities at any rank, restricted (RCC),
unrestricted (UCC) and spin-orbital (GCC). The Python side is
`python/ccgen/lagrangian.py`. In Planck, the Λ residual kernels go through
the same emit path as the T kernels, and a Jacobi/DIIS solver runs them with
T frozen.

| Piece | State | Gate |
|---|---|---|
| Spin-orbital Λ (1) | done | residual at PySCF GCCSD's t, λ ≤ 3e-11 |
| UCC Λ (2) | done | residual at PySCF UCCSD's t, λ ≤ 1.0e-10 (UCC λ is PySCF's, unscaled) |
| RCC Λ (2) | done | unrelaxed energy derivative against an FD of PySCF RCCSD's E_corr ≤ 5.6e-9 |
| Derivatives, every block | done | complex step exact (≤ 5.4e-15) through CCSDT, GCC/RCC/UCC |
| Unrelaxed 1- and 2-RDMs (3a) | done, Python | PySCF `make_rdm1`/`make_rdm2` ≤ 2.5e-10 (RCC), ≤ 1.1e-16 (UCC); E from the RDMs ≤ 8e-12 |
| Λ kernels in Planck (3b) | done, RCC and UCC, any rank | emitted C++ text against the Python Λ residual ≤ 2e-15 relative, every block: RCC ranks 2–4, UCC ranks 2–3 |
| Λ solver, T frozen (3c) | done, RCC and UCC | `water_rccsd_lambda_631g`, `oh_uccsd_lambda_631g`: every λ block's rms against PySCF, atol 1e-9 |
| Rank-4 Λ solve (3c) | done, RCC | `h6_rccsdtq_lambda_sto3g`: every λ block (both rank-4 Sz sectors) against a numpy Λ-CCSDTQ, atol 1e-9 |
| λ in the `.ccamp` file (3c) | done, RCC and UCC | `water_rccsd_lambda_restart_631g`: a `guess density` restart converges T and Λ in one iteration each, to the cold-start λ; `planck-cc-amplitude-checkpoint`: λ round trip, T-only rewrite drops λ, v3 reads without λ, truncated λ errors, orbital rotation |
| 1-RDM kernels and assembly in C++ (3d) | done, RCC and UCC; 2-RDM open | `water_rccsd_density_631g`, `oh_uccsd_density_631g`: block rms, traces and natural occupations against PySCF `make_rdm1`, atol 1e-9; `test_density_emit.py`: emitted text against the Python ∂L/∂f ≤ 1e-12, RCC and UCC ranks 2–3 |
| Dipole, natural occupations and orbitals (3e) | done, RCC and UCC | `water_rccsd_density_631g`, `oh_uccsd_density_631g`: dipole and total natural occupations against PySCF `make_rdm1`, atol 1e-9; natural orbitals in the `.hfchk` (v9), `chkdump --natural N` |
| ΛCCSD(T), CCSDT(Q)_Λ, analytic CC gradients (4) | separate decisions | |

Python gates: `python/ccgen/tests/test_lambda_{equations,spatial,ucc,density,emit}.py`,
`test_density_emit.py`.
PySCF-based tests skip without PySCF. `test_lambda_emit.py` takes ~150 s
because of the rank-4 emit.

Not gated numerically:
- the rank ≥ 4 sector blocks (`t4_aaabaaab`) in the Python equations (the
  emit gate covers them at rank 4);
- ranks 5–6, which take the same path;
- a UCC rank-4 Λ solve.

## Why it matters

Coupled cluster is not variational, so the energy alone gives no densities
and no cheap derivatives. The Λ equations make the CC energy stationary by
adding a left-hand state ⟨0|(1 + Λ):

    L(T, Λ) = ⟨0| (1 + Λ) H̄ |0⟩,   H̄ = e^{−T} H e^{T}

Stationarity in Λ gives back the T equations; stationarity in T gives the
Λ equations, one linear set per rank. With T and Λ converged, every
first-order property is an expectation value of (1 + Λ) and e^{−T} … e^{T}.

| Consumer | Needs beyond Λ | Elsewhere |
|---|---|---|
| Unrelaxed CC 1- and 2-RDMs, dipoles, natural orbitals | the density kernels in Planck | 3d–3e |
| ΛCCSD(T), CCSDT(Q)_Λ, CR-CC(2,3) | a Λ-weighted left vector in the perturbative energy | `docs/CCSDT_Q_SCOPE.md` |
| Analytic CC gradients | the CC orbital Lagrangian from the RDMs and a Z-vector | own scope; `rhf_response`/`uhf_response` have the Z-vector machinery |
| EOM-CC left states and transition properties | EOM itself | own scope |

Hand-written Λ-CCSD exists in every code; Λ-CCSDT and Λ-CCSDTQ almost
nowhere.

## The route: differentiate the Lagrangian

    L(T, Λ) = E(T) + Σ_μ λ_μ R_μ(T)

The Λ residual is ∂L/∂t_ν = ∂E/∂t_ν + Σ_μ λ_μ ∂R_μ/∂t_ν, with
∂R_μ/∂t_ν = ⟨μ|[H̄, τ_ν]|0⟩. Each Λ term is an L term with one t factor
removed and its indices freed. The terms where Λ touches only τ_ν (linked
but not connected) come out of the algebra, so no connectivity rule is
needed. The densities are the same derivative in another variable: ∂L/∂f
and ∂L/∂v.

The T equations come from the diagram engine, the default of
`generate_cc_equations`, `--engine` and `PLANCK_CC_ENGINE` (3.0 s against
Wick's 615 s at CCSDT, `docs/CCGEN_DIAGRAM_REPRESENTATION.md`).

Routes not taken:
- Wick projection of ⟨0|(1 + Λ)[H̄, τ_ν]|0⟩. It needs a de-excitation
  operator, a ket excitation with free indices and a linked-but-not-connected
  projection, at Wick's cost.
- Λ vertices in the diagram encoding: more work than differentiating, for
  the same terms.

### Conventions

- λ_n is `l<n>` with indices (occ..., vir...), e.g. `l2(i,j,a,b)`, which
  is PySCF's `l1[i,a]`, `l2[i,j,a,b]`. Each residual key gets its own λ:
  `l2`, `l4_aaabaaab`, `l2_abab`.
- Weight of λ·R:
  - GCC: 1/(n!)², PySCF's normalization (1/n! fails the gate).
  - UCC: 1/(n_α! n_β!)² per block. This is the GCC Lagrangian restricted to
    the stored blocks, so UCC λ is PySCF's λ.
  - RCC: 1/(n!)². Any weight is valid; it only rescales λ.
- `differentiate` returns G = ∂L/∂T with every element independent, in t's
  (vir..., occ...) layout. The Λ residual is G symmetrized over t's own
  symmetry, R = Σ_g s_g g(G): antisymmetrized for GCC and the same-spin UCC
  blocks, the pair symmetry for RCC.
- **Canonical Fock is enough for Λ; the densities need the f_ov terms.**
  - Production generates with `canonical_fock=True`, which drops every term
    with an f_ov factor. ∂/∂t removes a t factor, not f_ov, so the
    derivative of a dropped term is still zero. The Λ kernels therefore come
    from the same equations as the T kernels.
  - The densities differentiate with respect to f itself. ∂L/∂f_ov removes
    the f_ov factor and leaves a nonzero term: 2 f_ia t_ia in the spatial
    energy gives 2 t_ia, the leading piece of D_ov. Density terms are
    generated with `canonical_fock=False` and evaluated with f_ov = 0.
  - The PySCF gates use `canonical_fock=False` for a different reason: the
    reference. PySCF's SCF stops with |f_ov| = 1.1e-8 on H2O2 6-31G, and
    with the f_ov terms dropped the rank-1 residual sits at exactly that
    value. Planck's reference is exactly canonical.

## The pieces

### Spin-orbital Λ (step 1)

`lagrangian_terms(eqs, "gcc")` contracts λ onto each residual term.
`differentiate(lag, name)` then removes each `name` factor, renames dummies
so the freed indices take the pool names, canonicalizes and merges.

Gates:
- **Complex step** (ε = 1e-20i): Σ G·D equals dL/dε to ≤ 3.7e-15 at every
  rank of CCSD and CCSDT. Dropping one G term fails it.
- **PySCF:** at GCCSD's t and λ, the antisymmetrized G is ≤ 3e-11 (water
  STO-3G, C1 H2O2 6-31G). 1 % on λ2 makes it nonzero.

Term counts with canonical Fock, after merging:

| | λ1 | λ2 | λ3 | λ4 |
|---|---|---|---|---|
| Λ-CCSD | 54 | 32 | | |
| Λ-CCSDT | 193 | 91 | 32 | |
| Λ-CCSDTQ | 752 | 262 | 91 | 32 |

Λ-CCSDTQ generates in 1.3 s.

### RCC and UCC (step 2)

`lagrangian_terms(eqs, "rcc" | "ucc")` differentiates the adapted
equations directly, so λ never enters the spin adapters.

- **UCC:** at PySCF UCCSD's t and λ, every block's residual is
  ≤ 1.0e-10 (CH3 STO-3G, water⁺ 6-31G). The GCC weight 1/(n!)² on the
  αβαβ block misses by 8e-2.
- **RCC:** the spatial λ is not PySCF's, so the gate is the unrelaxed
  energy derivative. Λ is solved by GMRES at PySCF RCCSD's t, and dL/dε for
  a random Fock perturbation X (which has occupied–virtual elements) is
  compared with a four-point FD of PySCF's E_corr. Water STO-3G 4.8e-10,
  C1 H2O2 6-31G 5.6e-9, which is the FD's noise. Dropping one λ2 term misses
  by 9e-2.
- **Complex step** is exact for every RCC and UCC block through CCSDT.
  RCC Λ-CCSDT has 795 / 1141 / 345 terms and UCC up to 1133 per block,
  each generated in under 3 s.

### Unrelaxed densities (3a)

`density_terms(lag, spin)` returns ∂L/∂(f or v) per space block
(`differentiate_blocks`), from the f_ov-keeping equations. Total RDMs follow
by the chain rule through E = E_ref(h, g) + L(f(h, g), v(g)), in PySCF's
convention E = Σ h D + ½ Σ (pq|rs) Γ (UCC: ½ αα, 1 αβ, ½ ββ).

| | 1-RDM | 2-RDM | E from RDMs − E_CC |
|---|---|---|---|
| RCC water STO-3G (our spatial λ) | 7.8e-11 | 1.6e-10 | −2.6e-13 |
| RCC C1 H2O2 6-31G | 1.2e-10 | 2.5e-10 | 1.7e-13 |
| UCC CH3 STO-3G (PySCF's λ) | 1.7e-18 | 1.1e-16 | −7.2e-12 |
| UCC water⁺ 6-31G | 1.7e-18 | 1.1e-16 | −7.7e-12 |

The RCC rows compare our λ's densities with PySCF's from its own λ, so
they also show that the densities do not depend on how λ is parametrized.
Dropping one density term misses by 1e-4 to 8e-2.

### Λ kernels (3b)

`print_cpp_planck(..., lambda_=True)` (`--lambda` in
`generate_planck_cc_kernels.py`) differentiates the adapted T equations
(`lambda_residual_terms`, free indices in λ's occ-first layout). The terms
then take the T kernels' path: factorizer, merges and GEMM lowering,
unchanged. It covers RCC (`spin_adapt`) and UCC at any rank, undressed or
`derived`; the retired `recognized` route is refused. Differences from the
T emit:

- Every emitted function takes `const ArbitraryOrderRCCAmplitudes &lambdas`
  after `amplitudes`. `l<rank>[_<tag>]` binds from it the way
  `t<rank>[_<tag>]` binds from the amplitudes.
- Symbols carry `lambda_` (`compute_[ucc_]lambda_ccsd_doubles_residual`,
  `build_W_..._lambda_ccsd`), so the Λ files link beside the T ones.
- Each block is R = Σ_g s_g g(G). `block_symmetry_group`
  (`optimization/permutation.py`) derives the group from the block's spins
  at any rank: the signed permutations within each (space, spin) class,
  plus, for a balanced RCC sector, the closed-shell spin flip (α pairs ↔
  β pairs, sign +). That gives the t2 pair symmetry at rank 2,
  `AAB_TRIPLES_GROUP` at rank 3 (checked equal) and each UCC same-spin
  antisymmetrizer. G is folded by the group (`fold_external_symmetry`) and
  scaled by |G|, and the kernel's symmetrize pass forms R. The T kernels'
  j ≥ i half range is off.
- The entry point is `make_generated_[ucc_]lambda_<method>_kernels()`, a
  `GeneratedLambdaKernels`. It returns every block from one set of
  intermediates: the per-rank residuals by rank, then the tagged blocks in
  `sector_tags` order. The registry entry is
  `make_generated_lambda_kernels(rank, ucc)`.

CMake builds Λ kernels for every rank it builds T kernels for (rank 2
always, rank 3 with `PLANCK_CC_ARBITRARY_LOWER_RANKS`, rank ≥ 4 by
`PLANCK_CC_MAXORDER`, UCC with `PLANCK_CC_UCC`), always dressed. The T
kernels are unchanged by it.

Sizes:

| | Builders | File | Emit time |
|---|---|---|---|
| RCC Λ-CCSD | 107 | | |
| RCC Λ-CCSDT | 338 | | |
| RCC Λ-CCSDTQ | 2,558 | 18.7 MB | 138 s (factorizer 120 s) |
| UCC Λ-CCSD | 292 | 0.57 MB | |
| UCC Λ-CCSDT | 1119 | 3.3 MB | |
| UCC Λ-CCSDTQ | | 42 MB | |

Λ-CCSDTQ G has 7,835 / 15,717 / 6,489 / 522 + 661 terms, against 13.7k
T terms in total: the high-rank λ contracts down into the low-rank
residuals. The fold finds few images (doubles 15,717 → 15,545) because G is
not written pair-symmetrically. Canonical-form fold keys gave no gain on Λ
and stalled the emit (`docs/CCGEN_UCC_ORBIT_FOLD.md`).

**Gate** (`test_lambda_emit.py`): the emitted C++ text is evaluated with
numpy and every block compared with the Python Λ residual, RCC ranks 2–4
(both rank-4 Sz sectors) and UCC ranks 2–3, ≤ 2e-15 relative. Fixtures
carry production symmetry: each t and λ block is projected onto its group,
and UCC integrals are stored plain per spin block, as Planck stores them.
It fails by 1e-3 to 1.4 on any of these mutations:
- a permuted `l2` read;
- a flipped `l1` term;
- a dropped symmetrization.

Constraints on this path:
- **Operator names must not collide.** Derived operators are named
  `W_<factors>v_<block>_<tag>` and deduplicated by name, with the tag a
  hash of the contraction shape. A 16-bit tag collided at rank 4 (one
  T-CCSDTQ and four Λ-CCSDTQ names each covered two contractions), so one
  builder served two operators. λ1–λ3 were then off by up to 1.4e-4 while
  the undressed emit was exact. The tag is 8 bytes, and
  `_manifold_operators_impl` raises if a name covers two shapes.
- **UCC builder symbols carry `ucc_`** (`build_W_..._ucc_lambda_ccsdtq`),
  as the entry points do (`compute_ucc_...`). An RCC sector tag
  (`aaabaaab`) equals a UCC spin tag, and a builder with no `v` factor has
  nothing else spin-specific in its name. Without the marker, the RCC and
  UCC Λ-CCSDTQ files both defined
  `build_W_l4_aaabaaabt4_aaabaaabv_oovv_<tag>_lambda_ccsdtq` in the registry
  TU. `_builder_symbol` adds it at every definition and call site, and
  `test_ucc_emit_flag` pins it.
- **Factorial sweeps are restricted above six summed indices.** λ4·t4
  sums up to eight, and the full sweeps stalled the Λ-CCSDTQ emit.
  `_contraction_shape` and `_canonicalize` now sweep only within groups of
  indices with equal signatures. The merge classes are unchanged
  (`test_operator_identity` checks them against the pairwise predicate).
- **The text evaluator reads every `cc_gemm_contract` of a term.** A UCC
  same-spin difference is lowered to two calls; reading only the first
  drops the exchange half.
- **Generated TUs compile in shards.** The registry used to `#include`
  every generated file: ~76 MB of source in one `-O1` compile at rank 4
  with UCC, which swapped past an hour on 8 GiB without finishing. Each file
  is now `<stem>.h` (the residual-ops struct and every declaration) plus
  `<stem>_s<k>.cpp` (`ccgen/emit/shard.py`), compiled once into the
  `planck_cc_generated` library that `hartree-fock` and `planck-mpi` link.
  The registry includes only the headers (2.8 s, 0.48 GB). Shard counts are
  one table in `CMakeLists.txt` (`_planck_cc_shards`), sized for about
  1.4 MB per shard. Peak compile memory is 1.31 GB at 1.4 MB and 1.74 GB at
  2.8 MB; headers alone take 0.35 GB. GCC's `ggc-min-*` parameters barely
  lower it and can make a compile far slower.
- **The build-time generator runs on plain Python** (CMake's
  `Python3_EXECUTABLE`, which need not have numpy). Generation code must
  not import numpy; tests may.

### Λ solver (3c)

`cc_lambda .true.` in `%begin_scf`, after a generated RCC (`run_rccgen`)
or UCC (`run_uccgen`) T solve, calls `solve_lambda_after_t`, which calls
`run_generated_lambda_iterations`. The Λ equations are linear in λ.
- **Kernels:** the caller passes them in (`make_generated_lambda_kernels`),
  as it does the T kernels. The runtime TU does not include the registry,
  because the test binaries that link the runtime
  (`planck-cc-all-sectors-bundle`, `-amplitude-sector-seed`,
  `-arbitrary-solver`) do not link the registry.
- **Update:** the T solver's Jacobi/DIIS step, with T frozen.
- **Denominators:** the T denominators D scaled per block by c, where the
  Λ residual's diagonal is −c·D. ccgen derives c at generation time
  (`lagrangian.lambda_diagonal_scale`: RCC 1, ½, 1/9 at ranks 1–3; UCC 1),
  and the kernels carry it as `GeneratedLambdaKernels::diagonal_scale`.
- **Start:** λ = 0, so the first step is the perturbative λ.
- **Convergence:** residual rms below the T solver's tolerance. The run
  fails if Λ does not converge, and logs the rms of each λ block.

Gates, against the PySCF references in `tests/pyscf/cc_lambda_references.py`
(both pass; water 2.8 s, OH 0.4 s):
- `water_rccsd_lambda_631g` (core): the rms of λ1 and λ2 against the
  spatial Λ equations solved by GMRES at PySCF RCCSD's t;
- `oh_uccsd_lambda_631g` (extended, needs `PLANCK_CC_UCC`): the rms of
  every block against PySCF UCCSD `solve_lambda`.

Both atol 1e-9.

**Rank 4.** No code has RCCSDTQ Λ, so `cc_lambda_references.py rcc4`
builds the reference from ccgen's spatial equations in numpy. It solves
CCSDTQ by Jacobi/DIIS (E_corr equals Planck's to every printed digit and is
3.6e-7 above FCI), solves Λ by GMRES, and checks the result
independently: dL/dε by complex step against a central difference of E_corr
under f → f + εX, with X kept to the oo and vv blocks so the canonical-Fock
equations stay exact (2.2e-10). The gate is `h6_rccsdtq_lambda_sto3g`: C1
H6/STO-3G, three occupied and three virtual orbitals, every block within
2.2e-10 of the reference. The fixture has to be C1. On BH
the `l4_aaabaaab` sector is zero by symmetry, and on Be, λ1 and λ3 are zero
too. A `guess hcore` BH run also converged to an RHF solution 0.29 Eh above
the ground state.

**Λ cost.** Measured per iteration at 4 threads, Λ and T taking similar
iteration counts (15–19 Λ against 17–19 T):

| | T | Λ before | Λ after the ERI relabeling | Λ / T |
|---|---|---|---|---|
| water cc-pVDZ, rank 2 | 0.006 s | 0.017 s | 0.017 s | 2.8× |
| water cc-pVTZ, rank 2 | 0.051 s | 0.236 s | 0.136 s | 2.7× |
| H6 STO-3G, rank 4 | 0.280 s | 0.833 s | 0.833 s | 3.0× |

- **The ratio grew with the basis because of one term.** In Λ-CCSD singles,
  `R(i,a) += Σ_cde vvvv(c,d,a,e) W(i,c,d,e)` was 0.148 s of the 0.236 s
  iteration on cc-pVTZ. It is a plain GEMM, but `_gemm_lowering` uses vvvv
  only in place, and with `a` third no renaming of the summed indices makes
  it a matrix. The lowering now also tries the ERI's own symmetries
  (`SPATIAL_ERI_SYMMETRIES`, and for UCC the subset that keeps the spin
  block, `eri_permutations_for_block`), and only when the read is the same
  stored block. `vvvv(c,d,a,e) = vvvv(a,e,c,d)` is then `[a, (e c d)]` in
  place: 0.148 → 0.0155 s.
- **The T kernels changed too, and only where they had loops.** 17
  rank-4 contractions (RCC 5, UCC 12) were loops for the same reason. One
  of them is the quadruples ladder `t4 · vvvv(c,d,f,e)`, which is now a
  GEMM on `vvvv(d,c,e,f)`. Contractions that lowered before keep
  their plan, and the rank-2 and rank-3 T kernels are byte-identical.
  Gated by `test_lambda_emit.py` (a non-symmetry relabeling fails it by
  1.5e-2) and the generated CC and Λ regression cases.
- **Hoisting the T-only builders, the earlier plan, would not pay.** On
  H6 rank 4 they take 0.006 s of 0.83 s. The λ-dependent builders take
  0.18 s and the residual contractions 0.59 s. Λ has 2.6× the terms of T
  (31.2k against 12.0k at CCSDTQ), so a ratio near 3 that does not grow
  with the basis is about what the term count predicts.
- **What is left.** On cc-pVTZ the 0.127 s is spread: the ladder
  term (7.6 ms), seven `vmerge_oovv` builders (4–6 ms each), then a long
  tail. Merge builders call their sub-builders inline, so a sub-builder
  shared by two merges is built twice: Λ-CCSD makes 170 builder calls per
  evaluation for 107 builders. The T emit has the same structure.

**DIIS fix, found here.** BH's rank-3 warm start did not converge in 100
iterations: the residual sat at a 1e-10..1e-9 floor and the energy jittered
at 1e-9. `AmplitudeDIIS` solved the Pulay system with the raw error inner
products (~1e-20) bordered by ±1. Rank-revealing QR then dropped the Gram
block and returned arbitrary weights summing to 1, the defect the SCF's
`solve_diis_coefficients` had already been fixed for. Every CC solver now
calls that helper (made generic over the error type, in
`src/base/diis_coefficients.h`). BH rank 3 converges in 39 iterations, and
the 20 passing CC regression cases are unchanged (the four failing ones are
the known RCCSDT routing cases).

### λ in the `.ccamp` file (3c)

`.ccamp` version 4 (`cc_amplitude_checkpoint.{h,cpp}`) appends two blocks
after the t sectors:

- **Orbitals.** The MO coefficients t was solved in, one matrix per spin.
- **λ.** `has_lambda`, then λ in t's layout (`by_rank`, sectors).
  `save_cc_amplitudes` writes λ only when given one, so a T-only rewrite
  leaves none behind. Versions 1–3 read with no λ.

A `guess density` / `guess full` restart reads both. λ seeds the Λ solve
(`initial_lambdas` in `run_generated_lambda_iterations`) only when the
stored t also seeded T; blocks it lacks stay zero.

- **Found on the way: restarts depended on SCF phases.** The SCF does not
  return the same MO signs from a different start: a `guess density`
  restart of water/6-31G flipped 7 of 13 columns against the `hcore` run
  that wrote the file. The stored t then seeds a wrong guess, so a restart
  took as many T iterations as a cold start (17). Plain t restarts had
  this defect too; earlier one-iteration checks restarted along the same
  SCF path. `align_checkpoint_to_orbitals` now rotates every occupied index
  of t and λ by U_oo and every virtual by U_vv, with U = C_storedᵀ S C_now
  per spin (for UCC, each axis's spin is its sector tag's letter). That
  covers sign flips and rotations within degenerate sets. If U_oo or U_vv
  is not orthogonal, the stored spaces differ from the current ones, and
  the run cold-starts with a warning. With the rotation, T and Λ each
  converge in one iteration.

### 1-RDM in Planck (3d)

`cc_density .true.` in `%begin_scf` (implies `cc_lambda`) computes the
unrelaxed MO 1-RDM after a generated RCC or UCC solve: spin-summed for RCC,
one matrix per spin for UCC (D_α and D_β live in different MO bases, so they
are not summed). It logs the rms of D_oo, D_ov and D_vv, the trace and the
natural occupations (`log_cc_one_particle_density`), with a `_a`/`_b` suffix
under UCC; the regression runner reads them as `cc_density_rms_D_*`,
`cc_density_trace*` and `cc_natural_occupation_<k>[_a|_b]`.

- **Kernels.** `print_cpp_planck(..., density=True)` (`--density`) generates
  the T equations with the general Fock, builds L, and emits ∂L/∂f per space
  block (`f_oo`, `f_ov`, `f_vo`, `f_vv`) in the block's slot order. Terms
  that still carry an f_ov factor after the derivative vanish on Planck's
  canonical reference and are dropped at generation time, so Planck never
  reads f_ov. The kernels take t and λ like the Λ residuals and go through
  the same factorizer and GEMM lowering. Their symbols carry `density_`
  (`_lam_tag`), so the density TU links beside the Λ TU.
- **Runtime.** `GeneratedDensityKernels` (block names and one compute
  function), `make_generated_density_kernels(rank)` for the RCC ranks the Λ
  kernels are built for, and `cc_one_particle_density`: D = ∂L/∂f + 2 on the
  occupied diagonal, symmetrized. That is `rcc_rdms` in
  `test_lambda_density.py`, whose result equals PySCF's `make_rdm1`. UCC:
  D_s = ∂L/∂f_ss + 1 on spin s's occupied diagonal (`ucc_rdms`).
- **Gate.** `test_density_emit.py` compares the emitted text, evaluated with
  numpy, to the Python ∂L/∂f at ranks 2 and 3, ≤ 1e-12 relative on every
  block. The reference keeps the f_ov-bearing terms on a fixture with f_ov = 0
  and off-diagonal oo/vv Fock elements, so it also checks the dropping. A
  sign flip in one `f_ov` term fails it.
- **End to end.** `water_rccsd_density_631g` (core) matches PySCF 2.15.0
  RCCSD `make_rdm1` from PySCF's own λ to every printed digit, on water/6-31G
  (`cc_lambda_references.py rcc_density`):

  | | Planck | PySCF |
  |---|---|---|
  | rms D_oo | 8.8657819104e-01 | 8.8657819105e-01 |
  | rms D_ov | 5.2074642832e-03 | 5.2074642765e-03 |
  | rms D_vv | 5.3433446386e-03 | 5.3433446369e-03 |
  | natural occupations 1–8 | 1.9999596401 … 0.0175677713 | identical |

  Planck's λ is the spatial one, PySCF's its own, so this also shows the
  density does not depend on the λ parametrization.
- **Size.** The density TUs are 16 / 39 / 254 KB (RCC) and
  42 / 139 / 656 KB (UCC) at ranks 2 / 3 / 4, one shard each.
- **UCC.** The emit runs on the UCC-adapted equations and gives
  `f_aa_{oo,ov,vo,vv}` and `f_bb_*`, with per-spin extents. The UCC fold
  by same-spin antisymmetry is skipped for densities: a 1-RDM block such as
  `f_aa_oo` has two free indices of one space and spin but no antisymmetry.
  `oh_uccsd_density_631g` matches PySCF UCCSD `make_rdm1` (from its own λ)
  on every block rms, trace and the first six natural occupations of each
  spin at atol 1e-9 (`cc_lambda_references.py ucc_density`).

### Properties (3e)

`report_cc_density_properties` (`rccgen.cpp`, used by RCC and UCC) runs
under `cc_density`. It builds the AO density P = Σ_s C_s D_s C_sᵀ, then:

- logs the dipole about the origin (`_compute_multipole_moments_for_density`,
  the SCF multipole code split to take a density);
- solves S P S c = n S c for the natural orbitals of the total density,
  sorted by descending occupation, and stores them on the `Calculator`.

The post-HF checkpoint save writes them as a general natural-orbital block
(`.hfchk` version 9: method label, coefficients, occupations). CASSCF could
move its own blocks there. `chkdump --natural N` writes orbital N as a cube,
and the fchk export carries the occupations and coefficients.

Against PySCF on the same AO density (`cc_lambda_references.py`): water RCCSD
dipole z −0.9917983673, OH UCCSD 0.8058608882, every printed digit; the total
natural occupations match too. Read back through `chkdump`, the stored
orbitals are S-orthonormal and sum to the electron count, to the fchk's
8-digit print precision.

## Open

- **Λ cost.** A Λ iteration is 2.7–3.0× a T iteration, and the ratio no
  longer grows with the basis (above). The next lever is building each
  sub-builder of a merge once per evaluation (63 of 170 calls repeat in
  Λ-CCSD); it applies to the T emit too.
- **Densities (3d), what is left.**
  - The 2-RDM: scoped in `docs/CC_TWO_RDM_SCOPE.md`. Kernels and gates
    now; storage and contractions wait for the CC gradient, its only
    consumer.
  - A rank-3 and rank-4 end-to-end density gate. The kernels are built and
    the rank-3 emit is gated against Python; no code has a CCSDT or CCSDTQ
    density, so the reference would be the numpy one (`rcc4`'s machinery)
    or FCI where CCSDTQ is exact.
- **Properties from rank 3 up.** No code has a CCSDT density to compare
  against; the gate would be dE/dε by central differences of the CC energy
  under a dipole perturbation against Σ D X.
- **ESP and charges from the CC density.** `electrostatic_potential` takes
  any AO density; it needs the CC AO density passed to the ESP report. The
  result is the unrelaxed ESP, not the energy derivative.

## Step 4: consumers (each its own decision)

- **ΛCCSD(T):** (T) with a Λ-dependent left vector, gated against PySCF's
  (T) gradient machinery where it applies.
- **CCSDT(Q)_Λ, CR-CC(2,3):** `docs/CCSDT_Q_SCOPE.md`.
- **Analytic CC gradients:** their own scope, after the densities pass in
  Planck. The new piece is the CC orbital Lagrangian from D and Γ.
  References: PySCF `grad.ccsd`, `grad.ccsd_t`.

## Risks

- **Conventions in C++.** A wrong factor or transpose still converges, to
  a wrong λ. The CC energy does not depend on λ, so only the λ and density
  gates catch it.
- **Dressing.** The retired dressed spin-adapted route
  (`docs/CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`) shows two correct
  transforms composing wrongly. The emit gate covers dressing after
  differentiation through rank 4 (RCC) and rank 3 (UCC).
- **ROHF.** Λ for ROHF references, where f_ov ≠ 0, inherits
  `docs/ROHF_CORRELATION_SCOPE.md`.
- **Memory.** λ doubles amplitude storage: at CCSDT, t3 and λ3 are both
  o³v³.

## Not in this scope

EOM-CC and linear-response CC (they share the left-hand operator algebra),
orbital-relaxed properties and gradients, ROHF references, frozen core, RI.
