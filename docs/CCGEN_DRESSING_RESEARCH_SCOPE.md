# Can composite dressed operators become a viable pathway in ccgen?

Research scope, opened 2026-12-22 on branch `research/ccgen-dressing`; updated
2026-12-22 with **R0–R3 offline measurements and Go/No-Go decision**. No
production code has been modified. Status lives in `vault/Status/`.

## Question

`ccgen` already has one working, value-gated dressing route — **derived
binary-subtree dressing** (`--dressing derived`, `factorize.py` +
`operator_identity.py`) — which is wired into production for both spatial RCC
and spin-blocked UCC. Its other route — **recognition dressing**
(`dressing.py`, matching six hand-seeded spin-orbital Stanton–Gauss
fingerprints) — was retired after failing spin-adaptation composition by 52 %
on Be/STO-3G and matching zero operators on UCC (`docs/CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`,
`docs/CC_GENERATOR_MODES.md`).

This scope asks the research question that remains open:

**Beyond single-contraction binary-subtree derivation, can composite /
similarity-transformed dressed operators ($F/W$ intermediates, $T_1$-dressed
integrals $\tilde{H} = e^{-T_1} H e^{T_1}$, or recursive $\bar{H}$ blocks)
ever become a correct, maintainable, and net-faster pathway in `ccgen` across
spatial RCC, UCC, rank ≥ 3, and Λ-CC — and if so, through which pathway?**

---

## Where this stands

| Mechanism | Status in `ccgen` | What it does / why it sits here |
|---|---|---|
| **Derived binary-subtree dressing** (`factorize.py` + `operator_identity.py`) | **Live & production** (`PLANCK_CC_DRESS_OPERATORS=ON`) | Extracts reused single-contraction subtrees *after* spin adaptation or UCC blocking, merges transpose-equivalent builders, lowers to `cc_gemm_contract` + BLAS. Value-gated 0/2536 through rank 4; 3.12× on LiH, 3.61× on CH4. |
| **Hand-seeded recognition dressing** (`dressing.py`) | **Retired & rejected (B6)** | Matches 6 spin-orbital Stanton–Gauss fingerprints (`Fme/Fmi/Fae/Wmnij/Wabef/Wmbej` + `tau`/`tau_c`). Does not compose with spin adaptation in either order; finds 0 operators on UCC; 7 `expectedFailure` tripwires retained. |
| **Composite / multi-term dressing** (additive $W = \sum_k B_k$, $T_1$-dressed $\tilde{H}$, or constructive $\bar{H}$) | **Unbuilt (this scope)** | Not yet scoped or measured against the current BLAS/GEMM-lowered derived baseline. |

---

## Basis for the suggestions

Every pathway and gate below is grounded in two concrete sources: **measured
evidence already in this repository** and **established coupled-cluster
compiler precedent in the literature**.

### 1. Codebase evidence (measured in `planck-refactored`)

- **Why recognition failed (`docs/CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`, `docs/CCGEN_TWO_DRESSING_ROUTES.md`):**
  1. *Subtraction fragility:* recognition subtracts what each matched operator
     absorbs from the remaining residual terms. Spin adaptation splits and
     merges terms, invalidating that subtraction (`dress → adapt`: 52 % short
     on Be/STO-3G).
  2. *Antisymmetry mismatch:* the seeded Stanton–Gauss definitions lean on the
     8-fold antisymmetry of `<pq||rs>`, whereas spatial `<pq|rs>` has only
     4-fold `+1` symmetry (13 spatial `v` index-space patterns vs 9 in GCC).
     Running recognition *after* spin adaptation (`adapt → dress`) fails with
     `‖diff‖ = 8.06e+02`.
  3. *Spin-tag blindness on UCC:* UCC factors are spin-tagged (`v_abab`,
     `t2_aaaa`), so bare-name fingerprints find 0 matches; tag-blind matching
     is unsound (collapses 12 distinct spin-tagged contractions onto one
     `Wmbej`).
- **Why post-adaptation derivation succeeded (`docs/CCGEN_TWO_DRESSING_ROUTES.md`, `docs/CCGEN_OPERATOR_IDENTITY_AND_REUSE.md`):**
  - Operating *after* spin adaptation (RCC) or spin-block splitting (UCC), with
    basis-aware symmetry (`SPATIAL_ERI_SYMMETRIES` vs antisymmetric) and
    numeric value gates on asymmetric extents (`no=3, nv=4`,
    `ucc_closed_shell_tensors(...)[1]`), achieved 0 disagreements across 34 GCC,
    25 spatial, 345 rank-3, and 2,536 rank-4 terms, cutting CCSD builders
    27 → 19 and CCSDTQ builders 254 → 69.
- **Where wall-clock time actually sits now (`docs/CCGEN_GENERATED_CC_COST.md`, `docs/CCSD_T_SIZE_SCOPE.md`, `vault/Status/Open Work.md`):**
  - After fixed-rank views (`ConstFixedRankView<N>`), OpenMP
    (`PLANCK_CC_OMP_COLLAPSE=3`), `merge_transposes`, `factor_builder_bodies=True`,
    GEMM lowering (`cc_gemm_contract`), and `EIGEN_USE_BLAS`, water dimer /
    cc-pVTZ CCSD runs at **0.59 s/iter** (~2.7× PySCF per iteration).
  - Remaining measured builder redundancies that single-contraction derivation
    cannot eliminate on its own:
    - **Linearly dependent builders (R2c):** four `W_t2v_oovv` builders in CCSD
      can be reduced to three contractions (≤ 1.06× estimated).
    - **UCC intermediate build share:** building intermediates accounts for
      roughly half of the UCC CCSD residual time (`docs/CCSD_T_SIZE_SCOPE.md`).
    - **Λ-CC builder repetition:** a Λ iteration costs 2.7–3× a T iteration;
      63 of 170 sub-builder calls repeat in Λ-CCSD (`vault/Status/Open Work.md` §2).
    - **Higher-rank $T_1$ proliferation:** at rank 3 and 4, $T_1$-bearing
      nonlinear contractions dominate term count even though they are algebraically
      absorbable into $T_1$-dressed integrals.
- **Hard architectural constraints (`docs/CC_GENERATOR_MODES.md`, `docs/CC_MPI_SCOPE.md`, `docs/ROHF_CORRELATION_SCOPE.md`):**
  - Spatial RCC is mandatory; `PLANCK_CC_DRESSING=recognized` is rejected
    before generation (B6).
  - Generated kernels compile in shards into `planck_cc_generated`.
  - Any viable dressing pathway must coexist with (or cleanly support) UCC,
    Λ-CC / 1-RDM / 2-RDM, future ROHF-CC (`f_ov ≠ 0`), and future MPI striping.

### 2. Literature and external-code precedent

- **Stanton, Gauss, Watts, Bartlett (JCP 94, 4334, 1991):** canonical
  spin-orbital $F_{ae}/F_{mi}/F_{me}/W_{mnij}/W_{abef}/W_{mbej}/\tau$
  factorization — the exact family `dressing.py` tried to recognize.
- **Koch, Christiansen, Kobayashi, Jørgensen, Helgaker (CPL 228, 233, 1994);
  Koch et al. (JCP 100, 4393, 1994):** the **$T_1$-transformed Hamiltonian**
  $\tilde{H} = e^{-T_1} H e^{T_1}$, used in PySCF, Dalton, and eT to absorb
  all $T_1$ contractions into $O(N^5)$-transformed integrals once per iteration.
- **Kállay & Surján (JCP 113, 1359, 2000; JCP 115, 2945, 2001):** MRCC's
  diagram-topology-driven recursive intermediate construction.
- **Hirata (JPCA 107, 9887, 2003 — TCE) and Matthews & Stanton (JCP 142,
  064108, 2015 — Aquarius):** algebraic distributive factoring (factoring common
  outer contraction partners *after* spin-case generation to form multi-term
  intermediates by construction, without pattern-matching subtraction).

---

## Possible pathways

### Pathway P1 — Post-adaptation distributive (multi-term additive) factoring on `factorize.py`

- **Idea:** Extend `factorize.py` + `operator_identity.py` *after* spin
  adaptation (RCC) or spin-block splitting (UCC) so that whenever multiple
  terms contract distinct inner tensors $B_1, B_2, \dots, B_m$ against the
  **same** outer tensor $X$ with identical contraction wiring (up to transpose),
  the optimizer emits one composite sum $W = \sum_k c_k B_k$ and one
  contraction $W \cdot X$ instead of $m$ separate contractions. Combine this
  with linear-combination builder deduplication (generalizing R2c and Λ-CC
  sub-builder sharing).
- **Why it fits `ccgen`:**
  - Valid by exact algebraic distributivity ($A\cdot X + B\cdot X = (A+B)\cdot X$)
    in *every* basis (GCC, spatial RCC, spin-blocked UCC, Λ-CC, and future
    non-canonical ROHF-CC with $f_{ov} \ne 0$).
  - Needs zero hand-seeded operator definitions and zero `<pq||rs>`
    antisymmetry assumptions, completely bypassing the recognition composition
    bug.
  - Preserves the existing `MOBlockCache`, `.ccamp` v4 checkpointing, and
    `cc_gemm_contract` lowering unchanged.
- **Open question:** Once `cc_gemm_contract` + BLAS already collapses the
  heaviest $O(o^2 v^4)$ and $O(o^3 v^3)$ contractions, how much *wall-clock*
  headroom does additive factoring actually unlock on CCSD, CCSDT, UCCSD, and
  Λ-CCSD?

### Pathway P2 — $T_1$-transformed Hamiltonian ($\tilde{H} = e^{-T_1} H e^{T_1}$) at the integral boundary

- **Idea:** Instead of expanding all $T_1$-nonlinear terms in `ccgen` and
  attempting to dress them back out, generate the **$T_1$-free** residual
  equations in `ccgen` (amplitudes $T_2, T_3, \dots$ contracting with
  similarity-transformed integrals $\tilde{f}, \tilde{v}$, plus the $T_1$
  residual from $\tilde{H}$), and transform the MO integrals once per CC
  iteration using $X = I - T_1$ and $Y = I + T_1^T$ in $O(N^5)$ via BLAS3
  quarter-transforms.
- **Why it is attractive:**
  - Eliminates *every* $T_1$-bearing nonlinear term (including `tau`/`tau_c`
    and all $T_1$-dependent pieces of $F$ and $W$) algebraically before
    code generation — drastically shrinking term count, shard compile time,
    and generated code size at ranks 2, 3, and 4.
  - Works identically for spatial RCC and spin-blocked UCC (each spin channel
    transforms with its own $T_{1\alpha}$ / $T_{1\beta}$) with no
    spin-adaptation composition hazard.
  - Directly explains a large part of why PySCF's CCSD is ~2.7× faster per
    iteration than Planck's generated CCSD on water dimer / cc-pVTZ.
- **Open question:** Does the $O(N^5)$ per-iteration integral transform pay for
  itself on Planck's target sizes (small-to-medium molecules through
  water dimer / cc-pVTZ), and how cleanly does it compose with CCSD(T),
  Λ-CC (which needs $\tilde{H}$ derivatives or untransformed $\bar{H}$),
  non-canonical ROHF ($f_{ov} \ne 0$), and `MOBlockCache` memory?

### Pathway P3 — Constructive (forward) $\bar{H}$ / recursive BCH generation

- **Idea:** Replace flat expansion-then-matching with forward construction of
  $\bar{H} = e^{-T} H e^T$ intermediates directly from diagram topology or
  sequential contractions (Kállay–Surján / GeCCo style), emitting the dressed
  intermediates by construction rather than subtracting fragments from a flat
  residual.
- **Why it is worth evaluating (and why it is harder):**
  - Avoids the subtraction defect of recognition by construction and extends
    naturally to 3-body $\bar{H}_3$ intermediates at rank 3–4 (CCSDT, CCSDTQ).
  - However, constructing $\bar{H}$ before spin adaptation still faces the
    spin-integration problem for closed-shell spatial storage, so it either
    requires a spatial spin-integrated $\bar{H}$ algebra (non-trivial research)
    or runs only on spin-blocked UCC / spin-orbital representations.

### Pathway P4 — Basis-specific recognition (re-deriving spatial & UCC Stanton–Gauss sets)

- **Idea:** Retain the recognition matcher in `dressing.py`, but derive and
  verify separate spatial (~18–19 operators across 13 `v` patterns) and UCC
  (~30 spin-blocked operators) fingerprint families instead of reusing
  spin-orbital definitions.
- **Expected standing (control / baseline to beat or rule out):**
  - High maintenance burden (hand-curated families per basis, rank, and Λ),
    fragile subtraction semantics, quadratic hypothesis-search scaling at
    rank ≥ 5, and no automatic extension to ROHF-CC or approximate models
    (CC2/CC3). Included only as a negative control unless P1–P3 fail.

### Comparison matrix

| Pathway | Works on spatial RCC? | Works on UCC? | Works on Λ-CC & rank ≥ 3? | Runtime cost model | Implementation complexity |
|---|---|---|---|---|---|
| **P1 (Distributive factoring)** | Yes (post-adaptation) | Yes (post-blocking) | Yes (automatic) | Zero per-iter transform; extra $W$ memory | Low–Medium (Python optimizer only) |
| **P2 ($T_1$-transformed $\tilde{H}$)** | Yes (per-iter $X/Y$ transform) | Yes (per-spin $X_\sigma/Y_\sigma$) | Yes (rank 2–4); Λ needs care | $O(N^5)$ transform/iter; huge term reduction | Medium–High (C++ transform + ccgen mode) |
| **P3 (Constructive $\bar{H}$)** | Hard (spatial $\bar{H}$ algebra) | Yes | Yes (natural for $\bar{H}_3$) | Minimal FLOPs at rank 3–4 | High (new generator frontend) |
| **P4 (Basis-specific recognition)** | Only with hand-derived spatial set | Only with ~30 spin-blocked specs | Poor (fragile per method) | Same as P1/P3, worse scaling | High maintenance, brittle |

---

## Risks

1. **Silent correctness / value-loss risk (highest severity).**
   - This codebase has already seen five recognition fix attempts pass
     structural gates while worsening the energy (52 % short on Be/STO-3G),
     and a derived-route bug (`SPATIAL_ERI_SYMMETRIES`) pass Python structural
     checks before failing end-to-end energy.
   - *Mitigation:* Every prototype must pass numeric value-preservation gates
     on **basis-matched, asymmetric-extent fixtures** (`no=3, nv=4`,
     `ucc_closed_shell_tensors(...)[1]` for spatial, unrestricted tensors for
     UCC) **before** any C++ emission or timing is considered. Never use
     `random_tensors` (antisymmetrized) as a spatial correctness oracle, and
     never use `no == nv` (e.g., Be/STO-3G) as the sole layout check.
2. **FLOP-model vs. wall-clock mirage.**
   - `factorize.py`'s FLOP model counts scalar operations, not BLAS3 GEMM
     efficiency, cache traffic, or OpenMP overhead. A 2× FLOP reduction can be
     a 0.9× wall-clock regression if it replaces one large `dgemm` with several
     small materialized intermediates or increases peak RSS on $O(v^4)$ /
     $O(o^2 v^2)$ blocks.
   - Conversely, P2's $O(N^5)$ per-iteration $T_1$ transform can slow down
     small molecules (STO-3G / 6-31G) even while speeding up cc-pVTZ+, and
     changes DIIS / convergence trajectories if the transform is not exact.
   - *Mitigation:* Require A/B wall-clock **and** peak-RSS measurements on both
     small (CH4/cc-pVDZ `ccsdt`) and large (water dimer / cc-pVTZ `ccsd(t)`,
     water⁺ / cc-pVTZ `uccsd(t)`) fixtures before committing.
3. **Compile-time and binary-size regression.**
   - Adding composite builders or extra spin-block variants can inflate
     `planck_cc_generated` shard compilation time and object size (the exact
     issue that forced sharding in `CMakeLists.txt`).
   - *Mitigation:* Track total emitted C++ lines, builder count, and shard
     compile time alongside runtime in every evaluation.
4. **Ecosystem fragmentation across CC features.**
   - P2 ($T_1$-transformed $\tilde{H}$) changes the integral representation
     seen by the kernel. If CCSD(T), Λ-CC, 2-RDM, ROHF-CC ($f_{ov} \ne 0$),
     or future MPI striping (`docs/CC_MPI_SCOPE.md`) still require
     untransformed integrals, Planck could end up maintaining two parallel
     `MOBlockCache` / generator contracts.
   - *Mitigation:* Explicitly check Λ-CC, `(T)`, and `f_ov ≠ 0` compatibility
     during R2 before selecting P2.
5. **B6 configuration-discipline violation.**
   - `docs/CC_GENERATOR_MODES.md` prohibits exposing unvalidated dressing modes
     in production CMake or CLI switches.
   - *Mitigation:* Keep all R0–R3 prototypes in offline Python scripts/tests
     (or behind `ccgen.reproduction` / scratch benchmarks) until a pathway
     clears R3 and gets its own implementation scope.

---

## Investigation plan (R0–R4)

No production code changes until **R3** approves a pathway.

- **R0 — Profile the actual remaining headroom on the current baseline.**
  Measure, on the current `PLANCK_CC_DRESS_OPERATORS=ON` + `PLANCK_EIGEN_BLAS=ON`
  build:
  1. Water dimer / cc-pVTZ `ccsd(t)`: split per-iteration CCSD time into
     (a) $O(o^2 v^4)$ `vvvv` GEMMs, (b) $O(o^3 v^3)$ GEMMs, (c) intermediate
     builders, and (d) $T_1$-bearing terms vs $T_2$-only terms.
  2. Water⁺ / cc-pVTZ `uccsd(t)` and CH4 / cc-pVDZ `ccsdt`: same breakdown.
  3. Λ-CCSD: isolate the 63/170 repeated sub-builder share (`vault/Status/Open Work.md` §2).
  *Exit criterion:* A measured upper bound on how much time P1 (builder/sum
  reduction) and P2 ($T_1$ elimination) can possibly save. If irreducible
  $T_2$-only `vvvv`/`oovv` GEMMs already dominate >80 % of wall time on all
  targets, stop — composite dressing cannot move the needle enough to justify
  its complexity.

- **R1 — Offline Python prototype of P1 (post-adaptation distributive factoring).**
  Prototype additive factoring (`A·X + B·X → (A+B)·X`) and linear-combination
  builder sharing on `factorize.py`'s post-adaptation output for spatial CCSD,
  spatial CCSDT, UCCSD, and Λ-CCSD.
  *Checks:*
  - 0 disagreements on `test_factorize_value_preservation` (`no=3, nv=4`,
    basis-matched fixtures, both `canonical_fock` values).
  - Report term count, builder count, FLOP ratio, peak intermediate memory, and
    projected GEMM-call reduction vs current `--dressing derived`.

- **R2 — Offline audit of P2 ($T_1$-transformed $\tilde{H}$).**
  1. Generate $T_1$-free equations in `ccgen` (setting $T_1 = 0$ in the $T_2$/$T_3$
     manifolds while retaining the $T_1$ residual) for spatial CCSD, spatial
     CCSDT, UCCSD, and Λ-CCSD; record exact term counts, builder counts, and
     emitted C++ line counts vs current derived builds.
  2. Benchmark a standalone $O(N^5)$ MO→MO $T_1$ integral transform on Planck's
     existing BLAS3 kernels across the size ladder (water/6-31G*, CH4/cc-pVDZ,
     water dimer/cc-pVTZ) to find the crossover point where transform cost is
     smaller than the eliminated $T_1$ residual cost.
  3. Audit compatibility with `(T)`, Λ-CC / 1-RDM / 2-RDM, and `f_ov ≠ 0`
     (ROHF-CC).

- **R3 — Decision gate (Go / No-Go).**
  Compare four options in one table:
  1. **Status quo + targeted R2c / Λ sub-builder sharing** (no new dressing pathway).
  2. **P1** (post-adaptation distributive factoring).
  3. **P2** ($T_1$-transformed $\tilde{H}$).
  4. **P1 + P2** (if R1 and R2 show complementary gains).
  *(P3 is considered only if R0–R2 show rank-3/4 $\bar{H}_3$ dominates and
  neither P1 nor P2 captures it; P4 stays ruled out unless P1–P3 are all
  disproven.)*
  **Go threshold:** A pathway must demonstrate (a) 0/0 numeric value preservation
  on asymmetric basis-matched fixtures, (b) a projected ≥ 1.3× wall-clock gain
  on at least one production target (water dimer / cc-pVTZ `ccsd(t)`,
  water⁺ / cc-pVTZ `uccsd(t)`, CH4 / cc-pVDZ `ccsdt`, or Λ-CCSD) without
  regressing peak RSS or shard compile time, and (c) a clean story for Λ-CC
  and B6 configuration discipline.

- **R4 — Implementation scope (deferred).**
  Only if a pathway clears R3: open a separate implementation scope covering
  C++ emission, sharding, PySCF/FCI energy + iteration-count equivalence gates,
  and B6 mode registration.

---

## R0–R3 Results (measured 2026-12-22 on `research/ccgen-dressing`)

### Key codebase finding (R0)

`python/ccgen/optimization/factorize.py` **already implements** post-adaptation
distributive factoring on `t2` and `v` via `merge_operand_reads` (R2 and R2b:
collapsing 31 $o^3 v^3$ doubles contractions to 6 and forming
$\tau = t_2 + t_1 t_1$). What it **does not** merge are `t3` (at rank 3),
`t4` (at rank 4), `l2`/`l1` (in Λ-CC), or `t1`.

### Measured FLOP, term, and builder counts (R0 baseline vs R1/P1 vs R2/P2)

All counts use `factorize_equations(..., savings_fraction=1.0, merge_transposes=True)`
followed by `merge_operand_reads` (R0), then extended `merge_common_operand_reads`
on `t3` (true `AAB` pair-swap spellings `(0,1,2,3,4,5),(1,0,2,4,3,5)` for spatial
RCCSDT; identity spellings on all four `t3_*` blocks for UCCSDT), `l2`/`l1` for
Λ-CCSD, and `t1` (R1 / P1). P2 models $T_1$-free higher manifolds plus the
sparse $O(o v N^3)$ MO→MO $T_1$ transform (`4 * no * nv * (no+nv)^3` for RCC,
3× for UCC).

| Method & target dimensions | Variant | Residual terms | Builders | Total FLOPs | Ratio vs R0 |
|---|---|---:|---:|---:|---:|
| **Spatial RCCSD** (`no=10, nv=106`, water dimer/cc-pVTZ) | R0 (live baseline) | 73 | 52 | `2.892e+10` | 1.00× |
| | R1 (P1 ext: `+t1`) | 64 | 54 | `2.892e+10` | **1.00×** |
| | R2 (P2 $T_1$-$\tilde{H}$, incl. `6.62e+09` xform) | 16 | 18 | `3.208e+10` | **0.90×** |
| **UCCSD** (`no=5, nv=53`, water⁺/cc-pVTZ) | R0 (live baseline) | 201 | 121 | `1.559e+09` | 1.00× |
| | R1 (P1 ext: `+t1_aa/bb`) | 191 | 125 | `1.559e+09` | **1.00×** |
| | R2 (P2 $T_1$-$\tilde{H}$, incl. `6.21e+08` xform) | 58 | 40 | `1.848e+09` | **0.84×** |
| **Spatial RCCSDT** (`no=5, nv=29`, CH4/cc-pVDZ) | R0 (live baseline) | 490 | 130 | `6.464e+10` | 1.00× |
| | R1 (P1: `+t3` sound `AAB` or identity) | 325 | 168 | `2.386e+10` | **2.71×** |
| | R2 (P2 $T_1$-$\tilde{H}$, incl. `2.28e+07` xform) | 171 | 65 | `4.774e+10` | **1.35×** |
| | **P1 (sound `AAB`) + P2** | 79 | 97 | `1.774e+10` | **3.64×** |
| **UCCSDT** (`no=5, nv=19`, water⁺/cc-pVDZ) | R0 (live baseline) | 1330 | 395 | `3.238e+10` | 1.00× |
| | R1 (P1: `+t3_*` identity) | 952 | 513 | `1.505e+10` | **2.15×** |
| **Spatial Λ-CCSD** (`no=10, nv=106`, water dimer/cc-pVTZ) | R0 (live baseline) | 200 | 93 | `6.206e+10` | 1.00× |
| | R1 (P1: `+l2/l1/t1`) | 119 | 108 | `4.896e+10` | **1.27×** |
| | R2 (P2 per-iter xform / one-time xform) | 80 | 50 | `4.834e+10` / `4.172e+10` | 1.28× / 1.49× |
| | **P1 + P2** (one-time $\tilde{H}$ before Λ loop) | 53 | 57 | `3.940e+10` | **1.58×** |

### Numeric value-preservation gate (R1, `no=3, nv=4`, basis-matched physical tensors)

Evaluated with `ucc_closed_shell_tensors(3, 4, seed=7)[1]` plus physical
spatial `t3_aab` (antisymmetric in `(a,b)` and `(i,j)`, **no** `(a,c)/(i,k)`
symmetry) and pair-swap-symmetric `l2`:

| Case | Singles rel. err | Doubles rel. err | Triples rel. err | Gate |
|---|---:|---:|---:|---|
| Spatial RCCSD (P1 `+t1`) | `7.11e-16` | `9.95e-16` | — | **PASS** |
| Spatial RCCSDT (P1 `+t3` sound `AAB` spellings) | `6.54e-16` | `1.11e-15` | `1.29e-15` | **PASS** |
| Spatial RCCSDT (P1 `+t3` identity-only) | `6.54e-16` | `1.11e-15` | `1.29e-15` | **PASS** |
| *Mutation check:* Spatial RCCSDT (unsound $S_3$ `t3` spellings) | `5.57e-02` | `3.01e-01` | `5.43e-01` | **FAIL (caught)** |
| Spatial Λ-CCSD (P1 `+l2/l1/t1`) | `5.64e-16` | `6.85e-16` | — | **PASS** |

*Critical symmetry finding:* spatial `t3` represents the `ααβ` sector and does
**not** have full $S_3$ symmetry; assuming $S_3$ produces 5–54 % errors. Both
the sound `AAB` pair-swap (`(a↔b, i↔j)`) and identity-only spellings are exact
to `1.29e-15` and achieve the **same 2.71× FLOP reduction** on CH4/cc-pVDZ.

### R3 Decision Gate (2026-12-22)

1. **GO — Pathway P1 (extend `merge_operand_reads` to `t3`, `t4`, and `l2`/`l1`).**
   - Clears the R3 threshold decisively on higher-rank CC (**2.71×** Spatial
     RCCSDT, **2.15×** UCCSDT) and gives **1.27×** on Spatial Λ-CCSD, with
     `≤ 1.29e-15` numeric equivalence on asymmetric basis-matched tensors.
   - Requires **zero** C++ runtime, integral-cache, or checkpoint changes;
     works across RCC, UCC, Λ-CC, ROHF-CC, and future MPI striping; fully
     compliant with B6.
   - **Next (R4):** scope implementation in `python/ccgen/optimization/factorize.py`,
     add `test_factorize_value_preservation` gates for `t3`/`l2`/`l1` (including
     the $S_3$ mutation check), and measure real C++ wall-clock + shard compile
     time on CH4/cc-pVDZ `ccsdt`, `b_ucc3_sto3g`, and Λ-CCSD.
2. **DEFER — Pathway P2 ($T_1$-transformed $\tilde{H}$).**
   - Net **FLOP regression** on CCSD (`0.90×`) and UCCSD (`0.84×`) because
     R2/R2b already saturates CCSD and the $O(o v N^3)$ per-iteration transform
     exceeds the remaining $T_1$ cost.
   - Only worth revisiting later for **rank ≥ 3** (where P1+P2 adds an extra
     1.34× over P1 alone and shrinks terms `325 → 79` for compile-time relief)
     or **Λ-CC** (where $\tilde{H}$ is built once before the Λ loop, 1.58×).
3. **NO-GO — Pathways P3 (constructive $\bar{H}$) and P4 (basis-specific recognition).**
   - Unjustified given P1's 2.15–2.71× gain at a fraction of the complexity.

---

## R4 Implementation & End-to-End Verification (2026-12-22)

Pathway P1 was implemented in `python/ccgen/optimization/factorize.py`
(`merge_operand_reads`: extended to spatial `t3` with `_T3_AAB_SPELLINGS`,
spatial `t4` with identity spellings, UCC `t3_*` with identity spellings, and
spatial/UCC `l2` and `l1`), with compiled-C++ and asymmetric-tensor value/mutation
gates added to `python/ccgen/tests/test_merged_amplitude_reads.py`.

### Verification gates
- **`test_merged_amplitude_reads.py`:** **4/4 passed** (`test_ccsd`,
  `test_ccsdt` asserting `build_W_t3merge_` emission and compiled-C++ residual
  agreement, `test_lambda_ccsd_merge_emitted_and_exact` asserting `build_W_l2merge_`
  and `≤ 6.85e-16` residual agreement, and
  `test_ccsdt_unsound_s3_spelling_fails_value_gate` mutation check).
- **`test_factorize_value_preservation.py`:** all value-preservation tests pass
  (including rank-3/rank-4 RCC and UCCSDT `test_ccsdt_merge_is_value_preserving`).
- **Full `hartree-fock` rebuild (`MAXORDER=4`, `UCC=ON`, `DRESS_OPERATORS=ON`, `EIGEN_USE_BLAS=ON`):**
  all RCC, UCC, Λ, and density shards regenerated and compiled cleanly.
- **11/11 molecular CC regression gates passed** (`tests/run_regressions.py --suite all`):
  `ch4_rccsdt_generated_sto3g`, `lih_rccsdt_generated_sto3g`, `be_rccsdtq_sto3g`,
  `h6_rccsdtq_lambda_sto3g`, `b_ucc2_sto3g`, `b_ucc3_sto3g`, `b_ucc4_sto3g`,
  `water_rccsd_lambda_631g`, `oh_uccsd_lambda_631g`, `water_rccsd_t_sto3g`,
  `oh_uccsd_t_631g`.

### Measured C++ wall-clock A/B (Release, `OMP_NUM_THREADS=4`, Apple Silicon)

Every case matched the pre-P1 binary to all 10 printed decimals:

| Case | Before (R0) | After (P1) | Speedup | Energy check |
|---|---:|---:|---:|---|
| `water_rccsd_lambda_631g` | 0.303 s | 0.202 s | **1.50×** | exact (`-76.1193196213`) |
| `water_rccsd_lambda_ccpvdz` (scratch, sph) | 0.506 s | 0.372 s (med/3) | **1.36×** | exact (`-76.2400824587`) |
| `water_rccsdt_631g` (scratch, generated) | 0.819 s | 0.681 s (med/3) | **1.20×** | exact (`-76.1203959329`) |
| `oh_uccsd_lambda_631g` | 0.386 s | 0.330 s | **1.17×** | exact (`-75.4619959288`) |
| `lih_rccsdt_generated_sto3g` | 0.403 s | 0.388 s | **1.04×** | exact (`-7.8823242557`) |
| `b_ucc3_sto3g` | 0.206 s | 0.198 s | **1.04×** | exact (`-24.1892636164`) |
| `be_rccsdtq_sto3g` (`no=2, nv=3`) | 0.806 s | 0.898 s (med/3) | 0.90× | exact (`-14.4036550465`) |

*Note on `be_rccsdtq_sto3g`:* at `no=2, nv=3`, tiny rank-4 loop nests are
builder-dispatch-dominated, so `t4` merge builders add ~10% overhead there
while larger bases (`6-31G`, `cc-pVDZ`) gain 1.20×–1.50×.

---

## R4b — Shared Sub-Builders in `build_*_residual_ops` (2026-12-22)

Implemented in `python/ccgen/emit/planck_tensor_cpp.py`
(`_direct_sibling_deps`, `_topological_spec_closure`, `pass_siblings=True` in
`_emit_intermediate_builder`, topological local/move emission in
`_emit_residual_ops`). Every transitive sub-builder needed by a residual-ops
struct is now built **once** in topological order inside `build_*_residual_ops`
and passed by `const Tensor&` into dependent merge builders, freeing local-only
sub-builders when `build_*_residual_ops` returns.

- **Eliminated redundant builds:** 8 → 4 $O(o^3 v^3)$ `W_t2v_oovv` builds per
  iteration in CCSD; **0 repeated sub-builder calls** (down from 63/170) in
  Λ-CCSD; 0 repeated residual sub-builders across RCCSDT and UCCSD.
- **Gates:** `test_merged_amplitude_reads.py` **5/5 passed** (added
  `test_shared_subbuilders_called_once_in_residual_ops`); `test_lambda_emit.py`
  **7/7 passed** (compiled-C++ RCC CCSD/CCSDT/CCSDTQ + UCC CCSD/CCSDT);
  **11/11 molecular CC regression gates passed**.

### Measured C++ wall-clock A/B (Release, `OMP_NUM_THREADS=4`, Apple Silicon)

| Case | Pre-P1 (R0) | P1 only | P1 + Shared Sub-Builders | Total speedup | Energy check |
|---|---:|---:|---:|---:|---|
| `water_dimer_ccpvtz` (`ccsd(t)`) | — | 38.278 s | **23.831 s** | **1.61×** (vs P1) | exact (`-152.7012785675`) |
| `water_rccsd_lambda_631g` | 0.303 s | 0.202 s | **0.180 s** | **1.68×** | exact (`-76.1193196213`) |
| `water_rccsd_lambda_ccpvdz` (sph) | 0.506 s | 0.372 s | **0.304 s** | **1.66×** | exact (`-76.2400824587`) |
| `water_rccsdt_631g` (generated) | 0.819 s | 0.681 s | **0.587 s** | **1.40×** | exact (`-76.1203959329`) |
| `oh_uccsd_lambda_631g` | 0.386 s | 0.330 s | **0.279 s** | **1.38×** | exact (`-75.4619959288`) |
| `be_rccsdtq_sto3g` | 0.806 s | 0.898 s | **0.847 s** | 0.95× (1.06× vs P1) | exact (`-14.4036550465`) |
