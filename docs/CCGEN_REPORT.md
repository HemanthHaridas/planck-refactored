# ccgen: automatic coupled-cluster kernel generation, from spin-orbital algebra to a running production kernel

**A synthesis of the ccgen design documents, intended as the basis for a research
publication. Updated against the current production pipeline (post-B6, sharded
`planck_cc_generated`, OpenMP, fixed-rank views, GEMM lowering, CCSD(T)/UCCSD(T),
Λ-CC/1-RDM, and A4 tensor validation).**

Status — what is landed and what is open — lives in `vault/Status/Completion.md`
and `vault/Status/Open Work.md`, which are canonical. This report is the
architecture narrative, not the status board.

---

## Abstract

`ccgen` derives coupled-cluster (CC) residual equations at arbitrary truncation
order from the second-quantized Hamiltonian and emits C++ tensor kernels for the
Planck quantum-chemistry code. This report synthesizes its architecture and seven
investigations, each answering one question. (1) **Generation:** two engines — a
textbook Wick/BCH path and a diagrammatic path enumerating canonical
Kállay–Surján diagrams with a *solve-free* topological weight — produce identical
residuals; the diagrammatic path generates CCSDTQ in **3.0 s against 615 s**.
(2) **Validation:** with no per-term spin-orbital CCSDT oracle available,
correctness is anchored by reduction to PySCF-validated lower ranks and by
convergence to full configuration interaction (FCI) through CCSDTQ (~1e-12), under
the discipline that the generator is never its own oracle. (3) **Spin
adaptation:** an isolated layer maps spin-orbital equations to restricted (RCC)
and unrestricted (UCC) spatial form; it exists for **cost, not correctness**, and
is validated against PySCF `rccsd`/`uccsd` residuals to ~6e-16. (4) **Rank-4
multi-sector structure:** at rank 4 a spatial amplitude is no longer one tensor —
`t4` carries two independent S_z sectors, and storing one silently collapses
CCSDTQ onto CCSDT. (5) **Open-shell CC:** arbitrary-order UCC kernels reach FCI
to ten digits on an *open-shell* system. (6) **Factorization:** re-associating
each residual contraction into a minimum-FLOP-exponent binary tree both cuts cost
and *derives* the reused intermediates, which obey a rank-locality theorem and
are cumulative across the CC hierarchy. (7) **Production & performance:** the derived-operator route is wired end to end
with unconditional transpose merging (`merge_transposes`), `EMIT_FINGERPRINTS = ()`
(all-binary residual and builder nests), triples symmetry folding
(`AAB_TRIPLES_GROUP`), factored builder bodies, `ConstFixedRankView<N>` amplitude
reads, `cc_gemm_contract` GEMM lowering backed by BLAS, default-on OpenMP
(`PLANCK_CC_OMP_COLLAPSE=3`), and sharded compilation into `planck_cc_generated`.
Together with inlined tensor accessors, these eleven fixes brought CH4/STO-3G
generated RCCSDT from **103.86 s** (1 thread) down to **0.30 s (1 thread) /
0.28 s (4 threads)** against the hand-written **0.24 s**, beating the hand-written
solver wall-clock on **7 of 8** ladder rungs at 4 threads. The same pipeline now
ships rank-2+ RCC, CCSD(T)/UCCSD(T), arbitrary-order UCC (with derived dressing
and orbit folding), Λ-CC and unrelaxed 1-RDM kernels, and A4 checked tensor
boundaries (`docs/CC_TENSOR_VALIDATION.md`).

Two cost models built from a census of the emitted code preceded the profiling
campaign and went **one for two**; a twenty-minute profile found a defect neither
could see, because neither modelled work that should not happen at all. *Profile
before modelling* is the transferable result.

A second thread runs through the whole record and is reported here as a result in
its own right: **five separate defects in this system converged, self-consistently,
to a plausible wrong number**, and in every case the gate that should have caught
it passed because its fixture or its assertion carried more symmetry than the real
object. That failure mode, and the discipline that now guards against it, is §10.

---

## 1. Introduction

Coupled cluster is the standard for high-accuracy molecular electronic structure,
but its working equations grow combinatorially with truncation order: hundreds of
tensor-contraction terms at CCSDT, thousands at CCSDTQ. Hand-derivation does not
scale past the ranks a human can maintain, so automatic derivation is a
prerequisite for arbitrary-order CC. The quality of the *generated* code — its
FLOP scaling, its memory footprint, whether it can be trusted — determines whether
generation is a convenience or a production path.

`ccgen` addresses both halves. This report treats the system as seven connected
questions, each with a measured answer:

| # | Question | Answer (one line) | §|
|---|---|---|---|
| 1 | How are the equations generated? | Two equivalent engines; the diagrammatic one is ~200× faster and canonical by construction. | 3 |
| 2 | How do we know they are correct? | Reduction to PySCF-validated ranks + FCI-limit convergence through CCSDTQ; the generator is never its own oracle. | 4 |
| 3 | How do we get spatial RCC/UCC kernels? | An isolated adaptation layer, validated against PySCF residuals. It exists for cost, not correctness. | 6 |
| 4 | Does one spatial tensor per rank suffice? | No — at rank 4, `t4` has two independent S_z sectors. | 7 |
| 5 | Does this work open-shell? | Yes; UCC reaches FCI to ten digits on a doublet. | 8 |
| 6 | Can intermediates be *derived* rather than hand-seeded? | Yes — contraction-path factorization derives them, and they obey a rank-locality theorem. | 9 |
| 7 | Does any of it run in production? | Yes: sharded `planck_cc_generated` ships in `hartree-fock`/`planck-mpi` for `ccsd(t)`/`uccsd(t)`, rank 3/4+ RCC, UCC, and Λ-CC/1-RDM, beating hand-written RCCSDT on 7/8 rungs at 4 threads. | 5, 9.4, 10 |

A design principle runs through all of it: **every optimization is exactness-gated**,
and B6 (`docs/CC_GENERATOR_MODES.md`) retired the historical defective defaults so
production entry points reject unadapted RCC and recognized dressing before equation
generation. §11 is the record of where structural checks alone were insufficient,
and why.

---

## 2. Architecture

`ccgen` is a pipeline whose central data structure — a dictionary mapping each
excitation manifold to a list of `AlgebraTerm`s — is the seam that decouples the
front end (equation derivation) from the back end (canonicalization, lowering,
emission). That seam is what lets the derivation engine be swapped without
touching the consumer half, and what lets spin adaptation and factorization be
inserted as stages rather than forks.

```
  method name (ccsd, ccsdt, ccsdtq, …; plus Λ / 1-RDM / (T))
        │
        ▼   ENGINE: diagram (default, Kállay–Surján)  OR  wick (reference)
  raw residual   dict[manifold → list[AlgebraTerm]]
        │
        ▼   canonical_fock=True        drop identically-zero f_ov terms  (§5)
  canonical residual
        │
        ▼   spin-adapt                 GCC → spatial RCC (mandatory), or → spin-blocked UCC  (§6)
        │
        ▼   symmetry fold              fold external symmetry orbits (e.g. AAB_TRIPLES_GROUP)
        │
        ▼   derived dressing           factorize into binary trees + merge_transposes  (§9)
        │
        ▼   lower → emit → shard       ConstFixedRankView, cc_gemm_contract, OpenMP, shard.py
  planck_cc_generated   sharded C++ TUs: build_W_* builders + threaded residual kernels
```

**Derived dressing sits after spin adaptation structurally, not by accident.**
The retired `recognized` route had to run *before* spin adaptation because its
hand-seeded specs declared GCC layouts that did not compose with spatial
adaptation (`docs/CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`). `derived` runs *after*
spin adaptation (and symmetry folding), because it derives operators directly from
the adapted manifold, so every builder's layout and index spaces match the target
basis by construction. Placing `derived` early would declare one layout and build
another.

Each stage is independently testable, and each carries its own algebra-preservation
gate. Reaching a running binary is a further problem, treated in §5.

---

## 3. Equation generation: two engines, one residual

### 3.1 The problem

The textbook route — Baker–Campbell–Hausdorff expansion of the
similarity-transformed Hamiltonian, projection onto each excitation manifold, Wick
contraction — enumerates every algebraic term and deduplicates afterwards. The
work grows far faster than the surviving equation: at CCSDT roughly 78× more
intermediate terms are produced than survive, and CCSDTQ generation by this route
takes ~615 s. The term explosion also hides downstream structure — which
sub-contractions recur — until after a combinatorial dedup.

### 3.2 The diagrammatic front end

The diagram engine enumerates the distinct connected diagrams (Kállay–Surján
integer strings), **canonical by construction** — no term explosion, no post-hoc
dedup. Each diagram is assigned a signed weight computed from its topology alone:

- **Magnitude** = equivalent-vertex factor / 2^(equivalent-line-pairs +
  external-pairs), from the diagram's automorphisms and its bare-antisymmetric
  storage convention.
- **Sign** = crossing parity of the open oriented loops × (−1)^(loop count) × a
  species-dependent Fock factor.

The weight is **solve-free**: no reference solve, no stored table. This is the
load-bearing property — a weight requiring a per-rank numerical solve would cap
the generator at the highest rank a reference program could reach. The topological
weight reproduces all 30 PySCF-solved CCSD-doubles signed weights exactly.

### 3.3 Result

Both engines feed the unchanged downstream and produce the **same residual
tensor**. Their term *multisets* differ — the Wick path keeps `t1·t1·v` as two
`±½` terms, the diagram path merges them — but that is an exchange-symmetry
representational choice which lowers and emits to the same runtime accumulation.
Equivalence is therefore checked at the residual and emitted-kernel level, **never
by comparing term lists**.

| method | Wick generation | diagram generation | speedup |
|---|---|---|---|
| CCSDTQ | ~615 s | ~3.0 s | ~205× |

The diagram engine is validated end to end through CCSDTQ and is the **default**
in both `generate_cc_equations` (`engine="diagram"`) and CMake
(`PLANCK_CC_ENGINE="diagram"`). `wick` remains available as an opt-in independent
reference engine, and `project.py` holds the shared types both engines use.

---

## 4. Validation: correctness without a per-term oracle

### 4.1 The problem

There is no reference implementation to diff generated CCSDT equations against
term by term: PySCF ships no spin-orbital `gccsdt`, only spin-adapted
`rccsdt`/`uccsdt` and the perturbative `(T)`. A generator validated against itself
proves nothing.

### 4.2 A ladder of independent anchors

`ccgen` is validated the way MRCC and CFOUR validate arbitrary order:

- the full CCSD residual matches PySCF `gccsd.update_amps` to machine precision;
- CCSDT singles/doubles with `T3 = 0` reduce **exactly** to the validated CCSD;
- generated CCSDT solved to convergence reaches FCI on a 3-electron system;
- generated CCSDTQ solved to convergence reaches FCI on a 4-electron system, at
  **~1.1e-12** (Python solver) and `-14.4036551081` against PySCF `rccsdtq`
  `-14.4036551082` (C++ runtime);
- arbitrary-order **UCC** reaches FCI to ten digits on an *open-shell* system (§8);
- the diagram engine reproduces both the Wick residual and the FCI energy.

The load-bearing discipline: **no generation gate is pinned to
`generate_cc_equations` itself.** Every gate pins to PySCF, to FCI, or to a lower
rank already pinned to PySCF.

A four-electron closed shell is always an oracle, because CCSDTQ ≡ FCI there — so
a cheaper system than Be is a legitimate substitute. Rank ≥ 10 has **no** numeric
oracle: no small system makes CCSDTQP exact and PySCF has no quadruple/pentuple
amplitudes, so the arbitrary-order algebra above rank 4 is gated structurally.

### 4.3 A retracted defect, worth recording

Earlier notes documented a ~2–3 % weight error in the CCSD `t1·t2`-mixing doubles
terms. It was an artifact: the gate compared ccgen to a hand-transcribed *dressed*
(Stanton–Gauss) reference on random **off-shell** amplitudes, where the raw
projection and the dressed form need not agree term by term. On real amplitudes
both match PySCF. Two genuine fixes survive that investigation — canonical-Fock
mode (§5) and adding `is_dummy` to the canonicalization key.

---

## 5. Two structural invariants: the canonical Fock, and the route to a binary

### 5.1 The canonical-Fock invariant

Every Planck CC kernel receives a **canonical** Fock reference — `f_ov = 0`
identically, `f_oo`/`f_vv` diagonal — because all CC references route through
`build_rhf_reference` / `build_uhf_reference`, which construct
`f_ov = (Cᵀ F C)_ov` with `C` the converged SCF eigenvectors. No Brueckner,
semicanonical, or external-Fock entry point exists. (ROHF references reach FCI and
CASSCF, never CC.)

The consequence is not a footnote: every `f_ov`-bearing term in the CC algebra is
runtime-inert in Planck, and generation drops them at derivation time
(`canonical_fock=True`). This *dissolves* otherwise-hard questions — a dispute
over an `f_ov` term's coefficient is moot because Planck never evaluates it — and
it makes the canonical builder, not a hypothetical general-Fock oracle, the
validation boundary. Several coefficient controversies from the dressing work
resolved for exactly this reason.

### 5.2 Emission is not execution

A ccgen-emitted kernel is split into a header and per-shard `.cpp` files
(`python/ccgen/emit/shard.py`) compiled into the static library
`planck_cc_generated`, linked into `hartree-fock` and `planck-mpi`. Getting a
kernel *executed* is a separate problem from getting it *emitted*, and for a long
time the two were confused — kernels existed, compiled, and were never called.
Generated artifacts now enter a binary exclusively through
`src/post_hf/cc/generated_kernel_registry.cpp` (which includes only the generated
headers; the spin-orbital warm-start `.inc` and the plain rank-3 TU in
`tensor_backend.cpp` were removed 2026-10-12 as unreachable):

| artifact (sharded in `planck_cc_generated`) | how it enters | reached by |
|---|---|---|
| `ccsd_arbitrary_planck_generated` (+ `lambda`, `density`, `ccsd_t`) | registry, emitted in **every build** (rank floor = 2) | `rccgen.cpp` / `ccsd_t.cpp` (`ccsd(t)`, `cc2`, Λ-CCSD, 1-RDM) |
| `ccsdt_arbitrary_planck_generated` (+ `lambda`, `density`) | registry, behind `PLANCK_CC_ARBITRARY_LOWER_RANKS` | `rccgen.cpp` → arbitrary-order harness |
| `<method>_planck_generated` (rank ≥ 4; + `lambda`, `density`) | registry, behind `PLANCK_CC_MAXORDER` | `rccgen.cpp` → arbitrary-order harness |
| `<method>_ucc_planck_generated` (rank 2..`MAXORDER`; + `lambda`, `density`, `uccsd_t`) | registry, behind `PLANCK_CC_UCC` | `uccgen.cpp` → arbitrary-order UCC harness / `uccsd(t)` |

The build flags that gate generation and dispatch (post-B6,
`docs/CC_GENERATOR_MODES.md`):

| flag | gates | default |
|---|---|---|
| `PLANCK_CC_MAXORDER` | highest excitation rank emitted (`2..6`) | `3` |
| `PLANCK_CC_ARBITRARY_LOWER_RANKS` | enables generated rank-3 arbitrary-order RCC + Λ/density | `OFF` |
| `PLANCK_CC_UCC` | second emit pass for spin-resolved UCC + Λ/density + UCCSD(T) | `OFF` |
| `PLANCK_CC_DRESS_OPERATORS` | enables derived dressing for rank ≥ 3 RCC/UCC (rank-2 and Λ/density always use derived dressing) | `OFF` |
| `PLANCK_CC_ENGINE` | equation engine (`diagram` or `wick`) | `diagram` |
| `PLANCK_CC_OMP_COLLAPSE` | OpenMP `collapse(N)` depth on residual and builder nests (`0` disables) | `3` |
| `PLANCK_EIGEN_BLAS` | routes Eigen matrix products (including `cc_gemm_contract`) to BLAS | `ON` |
| `PLANCK_RCCSDT_BACKEND` (env) | `determinant` / `tensor` / `optimized` at run time | — |

**Two retired flags previously produced silent wrong answers** because their
historical defaults preserved defective behaviour: `PLANCK_CC_SPIN_ADAPT=OFF`
emitted unadapted spin-orbital algebra bound to spatial storage (~4× wrong,
measured factor 3.63 on Be CCSDTQ), and the former `PLANCK_CC_DRESSING` defaulted
to the retired recognition route. B6 (`docs/CC_GENERATOR_MODES.md`) removed both
as configurable CMake options: spatial RCC is mandatory (`PLANCK_CC_SPIN_ADAPT=1`
is a constant compile definition; `OFF` fails before `project()`), and
`PLANCK_CC_DRESS_OPERATORS` selects derived dressing exclusively. The lesson
stands: **check the build cache before the code**, and diff the whole cache rather
than the flag you changed.

A third trap hid all of this. `choose_determinant_backstop` routes any case with
`nso ≤ 16 && ndet ≤ 10000` to a determinant-space teaching backstop that **calls
no generated code**, and most CC regression cases land there. For a long time the
one case above the threshold *asserted* `kernels=hand-optimized` — green for its
entire life while never executing the kernel it was added to protect. The backstop
binds the **hand-written** path only; `PLANCK_RCCSDT_BACKEND=optimized` routes
through `rccgen.cpp` and never consults it, so small systems *can* exercise the
generated route (LiH/STO-3G does, in 5 s). Several ccgen documents still record
the threshold as universal; it is not.

---

## 6. Spin adaptation: spin-orbital to spatial

### 6.1 Why the layer exists — cost, not correctness

This is the fact most worth keeping straight, because it inverts the intuition.
**The GCC equations already give the right closed-shell answer**: evaluated on
spin-orbitals from an RHF reference, ccgen's GCC energy matches PySCF RCCSD
`e_corr` to 1e-8 and PySCF GCCSD to 7e-9, since GHF-CC and RCC are
energy-equivalent for a closed shell.

RCC/UCC are therefore **not needed for the right number**. They exist to exploit
spin symmetry for efficiency — the spin-orbital representation costs ~16× the `t2`
storage and ~64× the doubles-contraction FLOPs of the spatial one, a ratio of
`2^(2·rank)` that grows with system size. That makes this layer a *performance*
prerequisite for replacing the hand-written solvers, not a correctness one.

### 6.2 Where it sits, and the two directions

An insertable stage consuming and producing `AlgebraTerm`s, so generation,
canonicalization, lowering and emission are untouched, and it is engine-agnostic
by construction. It does **not** add a spin field to `Index` — that identity
`(name, space, is_dummy)` is baked into every canonicalize/Wick/diagram hash, and
perturbing it would invalidate the validated GCC path. A lightweight `SpinIndex`
wraps a spatial index instead.

- **UCC keeps the blocks resolved.** One residual per stored block
  (`doubles_aaaa`, `doubles_abab`, `doubles_bbbb`). The raw GCC coefficients come
  through unchanged — this half is bookkeeping.
- **RCC collapses them under α ≡ β.** This is where the real derivation lives and
  the only place coefficients genuinely change: the familiar `2J − K` structure
  *emerges from the merge*. The exchange term is not an extra input; it is what
  the collapse produces.

### 6.3 Four traps, each of which passed a gate first

1. **A synthetic `v` hid the exchange entirely.** A `block_exists` filter looked
   like a harmless optimization. Every gate to that point used a
   spin-conserving-per-line synthetic `v` whose forbidden blocks are *zero*, so
   the filter only ever dropped zeros. On a real antisymmetric `<pq||rs>` those
   blocks are nonzero — **they are the exchange** — and the filter discarded them
   (residual off by ~0.06). The fix, `ucc_integrate_term_antisym`, re-expresses
   each forbidden factor into its allowed block via bra/ket swaps carrying `−1`;
   that `−1` *is* the `−K`.
2. **Rank-4 hardcoding dropped valid higher-rank terms.** Generalized to rank-2n:
   a factor maps to an allowed block iff `sorted(bra_spins) == sorted(ket_spins)`,
   with the within-group permutation parity giving the sign.
3. **Line-swap antisymmetry is not axis antisymmetry.** The `aab`/`abb` `t3`
   blocks are antisymmetric under the occ-pair swap alone and under the vir-pair
   swap alone, but **symmetric under the joint swap** — and a physical line swap
   *is* the joint swap. The value must be `sign(P) × blk[canonical-line-order]`
   where `P` permutes **lines**, not axes.
4. **Rank 4 has two independent S_z sectors** — §7.

**The pattern across all four:** a fixture with more symmetry than the real object
cannot see a defect that abuses symmetry. That recurs throughout this system (§10).

### 6.4 Validation

Unlike the GCC case the adapted targets *have* per-residual oracles, so adapted
equations are checked directly against PySCF rather than only at the FCI limit.
RCC reproduces the GCC residual on real integrals to ~1e-16 and vanishes at
PySCF's converged RCCSD amplitudes; UCC matches PySCF UCCSD to **~6e-16** across
all five blocks. Three interface corrections cost the most time and are worth
carrying: the closed-shell oracle is a **per-target pairing**, not a block sum;
the PySCF amplitude mapping is a **transpose**, not a rename; and `f_ov` must be
zeroed on **both** sides — one-sided is worse than neither.

---

## 7. Rank 4 breaks the one-block assumption

Spin-adapting to a spatial equation is exact at ranks 1–3 with a single amplitude
block per rank. **At rank 4 it is not.**

| block | S_z sector | independent? |
|---|---|---|
| `t4` (reference) | `aabbaabb` | yes |
| `t4_aaabaaab` | `aaabaaab` | **yes — not reducible to the reference** |
| `abbb…` | — | folds onto `aaab` by spin flip |

`aaab` is not derivable from `aabb` — proven, not assumed, and not even through a
shared `tau`. The generalization is `⌊n/2⌋` sectors for rank `2n`, so rank 4 is
where the single-block assumption first breaks rather than a special case.

Every layer downstream must carry the *set*: the bridge names the sector, the
generator emits a residual per stored block, and the solver allocates and drives
each block from its own residual. Before that, the algebra referenced a block the
amplitude dict did not supply, and the solver iterated a fixed `targets` list, so
the second sector stayed zero. **The failure was invisible because CCSDTQ-with-no-T4
is a converged, self-consistent CCSDT answer** — nothing crashes, the energy is
simply 3e-6 short, which reads as a tolerance question. The recovered T4
contribution is −4.4e-6.

One correction worth keeping: the sector denominator is **identical to the
reference rank denominator**, not built from the sector's S_z layout. For an RHF
reference the orbital energies are spin-free, so `Σε_occ − Σε_vir` over the spatial
slots is the same for `aabb` and `aaab`. Denominators are keyed by rank alone.

Two independent implementations (a Python damped-Jacobi solver and the C++
block-keyed runtime) reach the same energy, and PySCF agrees to 1e-10.

---

## 8. Open-shell: arbitrary-order UCC

**UCC is RCC minus the spatial collapse.** The same generator, bridge, runtime,
solver and sector machinery serve both; UCC's defining property is *skipping* the
steps that fold spin blocks into one tensor per rank. Everything hard about it
follows from one consequence — **a quantity that is one thing under RHF is several
under UHF** — and every layer that assumed "one" had to learn "several":

| layer | RHF | UHF |
|---|---|---|
| amplitudes | one tensor per rank | one per `(rank, tag)` sector |
| denominators | one per rank | one per block — `abab` differs in **shape** |
| ERIs | 7 named members | **24** arrays (7 `aaaa` / 10 `abab` / 7 `bbbb`) |
| Fock | `f_oo`/`f_ov`/`f_vv` | per-spin blocks |
| orbital counts | one `(n_occ, n_virt)` | **four** counts |

The block vocabulary is **derived, never negotiated**: one array per orbit of the
16 o/v patterns under each tag's own symmetry group. A mixed block's orbits are
smaller — two of the four permutations map `abab` to `baba`, so they are not its
symmetries — which is why it needs 10 arrays where a same-spin tag needs 7. The
C++ and the emitter derive that independently from the same rule and are gated
against each other.

Validated end to end on B/STO-3G (doublet, 3α/2β):

```
ucc2  -24.1892581442   == hand-written UCCSD, exactly
ucc3  -24.1892636163   T3 recovers 80.1 % of the UCCSD→FCI gap
ucc4  -24.1892649766   == in-tree FCI, all ten digits
```

**`ucc4 == FCI` on an open-shell system is the strongest single UCC gate**, and
the reason it exists at all overturned the plan's own conclusion. That plan
reasoned exactness needs `n_elec ≤ 4`, a worthwhile T4 needs ≥2 electrons of each
spin, and open shell needs `n_α ≠ n_β` — and 4 electrons with 2 of each spin is
closed. That is **true at four electrons** (triplet Be is 3α/1β, its `aabb` T4
sector is identically zero, and UCCSD already *is* FCI there — measured, so a
broken T3 or T4 would pass). But it is wrong as a generalization: B/STO-3G has
only **2 alpha virtuals for 3 alpha electrons**, so T5 is unreachable and CCSDTQ
is exact. **The orbital count enforced what the electron count could not.**

Two lessons generalize past CC. First: **an exact rational ratio is evidence of a
constant, and a constant is as likely to be a configuration default as a
coefficient bug** — `cc_damping` defaults to 0.8 and the Jacobi update is
`δ = damping·R/D`, so iteration 1 sits at exactly 80 % of MP2 on every channel,
which masqueraded as a structural defect. *Grep the knobs before theorizing about
the equations.* Second: **exactness is set by what the basis can reach, not by the
electron count alone.**

---

## 9. Factorization: deriving the intermediates

### 9.1 The FLOP win and the intermediate are the same act

Efficient CC implementations dress the residual into named intermediates
(`Wmnij`, `Wabef`, `Fae`, …) so contraction cost drops from O(n⁶) toward O(n⁵).
The conventional route hand-seeds each rank's set. The key observation is that
**the FLOP win and the intermediate are the same act of factoring**: a term
written as one n-ary contraction has a peak cost equal to the number of distinct
occupied/virtual indices it touches, re-associating it into a binary tree can
lower that peak, and the sub-contraction the tree materializes to achieve it *is*
a candidate intermediate. `t2·t3·v` drops from `o⁵v⁵` n-ary to `o³v⁴` when
`(t3·v)` is contracted first.

`ccgen` searches all binary associations of each term (≤5 factors, so exhaustive),
selects the minimum-peak-exponent tree, and identifies each internal node against
a canonical key — a match to a known operator is *reuse*, a non-match is *newly
derived*. Tree selection is made deterministic by a total-order key (peak
exponent, then a canonical fingerprint), so the derived set is a function of the
equations rather than of factor input order.

### 9.2 The rank-locality theorem

Within this optimization model — exhaustive per-term trees over diagram-generated,
canonical-Fock residuals — the derived operators obey a precise structure. Writing
`Rₙ` for the rank-n residual manifold, `Tₙ` for its highest-rank amplitude, and
`V·Tₘ` for an operator whose definition contracts the integral `V` with `Tₘ`:

1. **Rank-local generation** (structural). Every operator whose definition
   contains `Tₙ` is generated only in `Tₙ`-bearing terms — a definition containing
   `Tₙ` requires a `Tₙ` leaf, which the term must supply.
2. **Compositional separation** (structural). No operator whose definition
   contains `Tₙ` appears in a `Tₙ`-free term.
3. **Lower operators are not confined** (the main, non-obvious result). A
   `Tₙ`-bearing *term* can reuse a *lower*-rank operator, because association order
   can route it through a low-rank intermediate before touching `Tₙ`. Measured: 36
   such reuses in CCSDT triples, 64 in CCSDTQ quadruples. This refutes the natural
   conjecture that low-rank operators live only in `Tₙ`-free terms, and establishes
   that **operator composition, operator reuse, and excitation rank are three
   distinct concepts.**
4. **Cumulative across rank** (observed, CCSDT → CCSDTQ). Every operator derived
   at the lower rank is reused verbatim at the higher one; each rank adds only its
   own `V·Tₙ` family.

The implication is a **recursive intermediate library**: the same builder kernels
serve CCSD, CCSDT and CCSDTQ, and each rank extends the library by one family.

Across the hierarchy the operator count grows modestly while savings and footprint
explode, and a handful of operators always carry nearly all the benefit:

| metric (O=30, V=100) | CCSDT | CCSDTQ | CCSDTQP |
|---|---|---|---|
| distinct emittable operators | 24 | 43 | 59 |
| maximum single-operator FLOP savings | 4.1×10¹⁶ | 8.7×10²⁰ | 6.5×10²⁴ |
| largest operator footprint | 64.8 GB | 1.9×10⁵ GB | 5.8×10⁸ GB |
| maximum reuse count (one operator) | 77 | 479 | 2808 |
| operators for 99 % of savings (top-k knee) | 4 | 5 | 6 |

That concentration — fewer than 7 operators carrying 99 % of savings at every rank
— is what makes a memory budget nearly free: the long tail inlines at negligible
FLOP cost (§9.5).

### 9.3 Two dressing routes, and production was wired to the weaker one

ccgen has **two** routes producing dressed operators, and the distinction was
missed for months because they share no machinery:

| route | operators from | status |
|---|---|---|
| **recognition** | 6 hand-seeded spin-orbital fingerprints | **retired** — 52 % short on Be/STO-3G, five failed fix attempts |
| **derivation** | each term's own contraction tree | **wired to production, 2026-08-26** |

Recognition works by matching a sub-expression and **subtracting what the operator
absorbs from the remaining terms** — a subtraction only valid against the term set
it was computed for. Spin adaptation changes that term set, so the composition is
wrong in *either* order: dressing first computes the subtraction against GCC terms
that no longer exist after adaptation, and adapting first matches against spatial
terms whose operator *definitions* were derived in a basis where they were never
valid. Measured dressed Be/STO-3G CCSDTQ `E_corr` = −0.0247182895 against an exact
−0.0517746319, **52 % short**. Retired rather than fixed: five attempts each passed
their gate and made the energy worse.

**The retirement's decision stands; its stated reason does not generalize.** The
derivation route recognizes five of the same six Stanton–Gauss operators **on
spatial terms**, deriving them from contraction topology, so it never needed a
spatial fingerprint set — and it composes. The retirement's argument that a spatial
`Wmbej` "is several different operators, so deriving it is research, not porting"
is right about the antisymmetry (spatial has 13 `v` index-space patterns against 9
in GCC) but wrong in its conclusion: deduped, the two bases give 18 and 19
operators, and the derivation never needed the antisymmetry.

The derivation route was built eight days after recognition, shipped an emit
bridge that compiled, was deferred in its own commit ("CCSD dressing stays D7.3's
job"), and had **no production caller** for months. It also failed value
preservation when first measured — 23 of 66 GCC `ccsd` doubles terms, on the basis
where there is no spin adaptation to blame — via two defects, both now fixed:

- **Incomplete summed lists.** `node_to_term` recorded only the indices consumed at
  *that* tree step, while its factors are the whole subtree's leaves, so inner
  contraction indices bound to nothing and the emitted builder had no loop over
  them. Fixed by completing the summation (`used − free`) at the single upstream
  source. 20/52 → 0/50 malformed specs.
- **One name, several contractions.** `_derived_name` built names from sorted
  factor names plus a block signature, discarding slot order, so one `build_W`
  served two different contractions. Fixed by folding the contraction shape into
  the name; three properties of that shape key were each isolated by a failing
  case (slot *position* not free/summed: 21→13; positions not index *names*:
  13→6; same-tensor copies kept distinct: 6→**0**).

The route is now value-gated at ranks 2–4: **0 disagreements** on GCC and spatial
`ccsd` singles+doubles, on `ccsdt` triples (345 terms), and on `ccsdtq` quadruples
(**2536 terms**). Rank 4 is asserted separately because this codebase has twice
shown rank 3 does not predict it.

### 9.4 Operator identity: how finely should operators be distinguished?

The shape key that fixed correctness also **over-split** operators that are one
contraction up to a transpose (GCC 12→27, rank 3 26→83), collapsing the sharing
the factorizer exists to create. `symbolic_transpose` decides transpose-equivalence
**symbolically**, on the shape key rather than by comparing arrays, exact against a
numeric oracle at two fixtures × three seeds. Merging reaches the emitted C++:
**27→19 builders on `ccsd`, 254→69 at rank 4**, value-gated at 0/2536.

Two lessons carry. **Only sign-preserving symmetries may be folded** — using all
eight ERI permutations produced two false merges, because four members are odd and
hold only up to `<qp|rs> = -<pq|rs>`; this is the *same blind spot* that let the
52 % defect pass every symbolic check. And **the oracle's fixture must match the
basis**: ~30 of 48 apparent spatial misses were oracle false positives, pairs equal
only because the spin-orbital fixture antisymmetrizes `t2`.

`merge_transposes` is now wired **unconditionally** for `--dressing derived`
(`manifold_operators_with_plan`, `docs/CCGEN_GENERATED_CC_COST.md` #4): distinct
builders drop 288 → 91 at rank 3 and 1,615 → 239 at rank 4 (before
`EMIT_FINGERPRINTS = ()`), and wall-clock speedups measured **1.42×** on LiH/STO-3G
(1.02 → 0.72 s) and **1.52×** on CH4/STO-3G (16.65 → 10.98 s) with identical
energies. The earlier operator-count model (1.02×–1.20×, "compile time, not speed")
had priced all operators as equal-cost and underestimated the gain because merging
eliminated the most expensive rank-6/rank-8 builders.

### 9.5 Memory-aware and cache-local emission

The factorized emitter selects and materializes intermediates by **FLOP savings
alone**, reading neither footprint nor build-loop cache behaviour. That is
measurably suboptimal on three axes, each now addressed by a flag-gated pass:

- **Selection ignored memory.** The FLOP-savings and savings-per-byte rankings pick
  *different* top operators — the FLOP winner is 64.8 GB, the density winner
  0.02 GB (3000× smaller) at a higher flops/byte. Fixed by a per-operator footprint
  guard plus a total-budget joint selection that runs both greedy fills and takes
  the higher-savings set. Validated against an exact 0/1 knapsack (branch-and-bound
  with a fractional-relaxation bound — *not* an integer-weight DP, which zeros the
  small high-density operators): within **0.002 %** of optimal across a dense
  CCSDTQ budget sweep, so no exact solver is warranted. At CCSDTQP the footprints
  span 11 orders of magnitude and the exact solver does not terminate.
- **No feasibility guard.** The highest-savings operators are unmaterializable at
  scale — the rank-8 CCSDTQ intermediates are 194,400 GB each — yet a FLOP-only
  ranking would still select them.
- **Unshaped builder loops.** Each builder was one flat n-ary nest, so an operator
  meant to *save* FLOPs was itself computed above its factored cost, with loops
  ordered alphabetically rather than for stride. Applying the tree search one level
  down drops 10 of 24 CCSDT builders to their factored cost at scratch ~0.3× the
  operator's own footprint; a static stride metric then drives a summed-loop
  reordering that provably preserves the sum.

At a fixed budget the optimized emit beats the FLOP-only baseline on all three axes
**simultaneously**:

| at an 850 GB budget (CCSDTQ, O=30/V=100) | FLOP-only baseline | optimized |
|---|---|---|
| operators materialized | 15 | 26 (smaller) |
| FLOP savings retained | 1.40×10¹⁸ | **1.48×10¹⁸ (+5.68 %)** |
| total memory used | 850 GB | **691 GB (−19 %)** |
| builder loop stride penalty | 1.5×10¹⁶ | **2.3×10¹⁴ (−98 %)** |

The three objectives were never in tension; the baseline simply ignored two.

---

## 10. Performance, measured

### 10.1 The accessor: a 206× constant factor

Every CC kernel reads tensor elements through `operator()`. Those accessors were
defined **out-of-line in `common.cpp`** with no LTO configured, so each access was
a cross-TU call that heap-allocated one or two `std::vector<int>` and built a
`std::expected` before indexing — **two malloc/free pairs per element read, on the
innermost loop of an `o³v³` kernel**. Inlining them as flat row-major index
computations, energies bitwise-identical throughout:

| | before | after | speedup |
|---|---|---|---|
| rank-3 generated T3 residual (`bh3`) | 6.40 s | 0.031 s | **206×** |
| rank-3 hand-written T3 residual | 0.170 s | 0.0014 s | **121×** |
| rank-4 CCSDTQ per iteration (Be/STO-3G) | 38.5 s | 11.4 s | 3.4× |
| `water_rccsdt_sto3g` regression | 44.6 s | 0.39 s | **114×** |

The cost is per *access*, so it scales with call sites: **3416** in the generated
rank-3 triples residual against 186 hand-written. Counterintuitively the
generated-vs-hand ratio *widened* before it narrowed — the hand-written kernel is
*more* accessor-dominated (fewer FLOPs per access) and gained more.

**Rank 3 is not a proxy for rank 4.** Fixing only the fixed-rank accessors sped
rank 3 by 76× and left rank-4 CCSDTQ *completely unchanged*, because rank ≥ 4
kernels index exclusively through braced lists on `TensorND`/`DenseTensorView` —
23,338 accesses per residual evaluation, each copying into a fresh vector *before*
the out-of-line call. Their exclusion rested on a reading of signatures, not a
measurement. Two carried folklore figures were also retired: "~180× slower,
attributed to intermediates rebuilt inside loops" reproduced as ~37.6× with a
different cause, and loop fission — the originally hypothesized culprit — measured
at **0.62×**, i.e. faster.

### 10.2 The residual gap is a scaling defect

With the accessor fixed, a six-point ladder isolates what is genuinely structural:

| case | o | v | generated | hand-written | ratio |
|---|---|---|---|---|---|
| BH3/STO-3G | 4 | 4 | 0.0309 s | 0.00142 s | 21.8× |
| CH4/STO-3G | 5 | 4 | 0.0930 s | 0.00347 s | 26.8× |
| HF/6-31G | 5 | 6 | 0.5681 s | 0.01779 s | 31.9× |
| H2O/6-31G | 5 | 8 | 1.7232 s | 0.06316 s | 27.3× |
| BH3/6-31G | 4 | 11 | 3.3287 s | 0.09741 s | 34.2× |
| C2H4/STO-3G | 8 | 6 | 5.9509 s | 0.11875 s | **50.1×** |

**The ratio grows, with no plateau — a scaling defect, not a constant tax.** The
hand-written kernel is textbook, fitting `o^3.94 v^4.18` at 4.5 % residual. The
generated one fits `o^4.87 v^4.52` but at 21.4 %, and that residual is
**concentrated at high `v`** (the four lowest-`v` points fit to ≤5.5 %), so a
single power law does not describe it — evidence of multiple contraction regimes,
consistent with different terms wanting different orders and the emitter picking
none of them.

**The ladder is itself a methodological result.** Two earlier drafts quoted wrong
exponents. The four-point version concluded "the entire gap is in the occupied
index" — but three of those four shared `o=5`, so least squares had nothing to
separate and loaded all divergence onto `o`; its 6.5 % residual looked reassuring
*precisely because* it was overfitting a nearly-fixed variable. The five-point
correction was no better established: leave-one-out swung the `o` exponent across
−0.65..+1.12, not even holding its sign. **A power-law fit in k variables needs all
k varied independently, and the diagnostic is leave-one-out or the design-matrix
condition number — never the residual.**

### 10.3 The derivation route, end to end

The first wall-clock numbers for any dressed route, same input and same binary
configuration apart from `--dressing`:

| system | o/v | undressed | derivation-dressed | speedup |
|---|---|---|---|---|
| LiH/STO-3G | 4/8 | 5.12 s | **1.64 s** | **3.12×** |
| CH4/STO-3G | 5/4 | 104.56 s | **28.94 s** | **3.61×** |

Energies identical to all printed digits, and CH4 takes 15 steps either way — so
this is per-iteration work, not fewer iterations. Both land inside the modelled
2.0×–7.1× range, which is worth stating plainly because §10.2 gave good reason to
expect otherwise.

**Two caveats bind.** These are end-to-end solve times on two systems, one of them
off the §10.2 ladder; the two sets of numbers are **not comparable and must not be
combined into one ratio**. And two points cannot give exponents, so whether
dressing reduces the *scaling* or only the *constant* is unmeasured — precisely the
distinction §10.2 exists to make. Dressing addresses the same contraction-order
hypothesis as consuming the emitter's unused `_optimal_contraction_order`, by a
different mechanism, so the ladder should be re-run under `--dressing derived`
before that emitter change is attempted; the two fixes may overlap rather than add.

### 10.4 Closing the gap: eleven fixes and current standing

All eleven emitter and accessor defects identified after §10.1–§10.3 have been
fixed (`docs/CCGEN_GENERATED_CC_COST.md`):

1. **Per-kernel `ops` struct (#3, #6):** hoisting operator builds out of `_partN`
   chunks into a single `<kernel>_ops` struct (and removing duplicate locals) cut
   CH4 from 29.59 → 16.81 s (**1.76×**).
2. **Unconditional transpose merging (#4):** `merge_transposes` cut CH4 from
   16.65 → 10.98 s (**1.52×**).
3. **OpenMP on residuals and builders (#5, #8):** `#pragma omp parallel for
   collapse(3) schedule(static)` (`PLANCK_CC_OMP_COLLAPSE=3`, default since
   2026-11-20) threads both residual and builder nests with bitwise thread-count
   invariance (3.22× on HF/6-31G at 4 threads).
4. **All-binary residuals and builders (#7, #10):** setting `EMIT_FINGERPRINTS = ()`
   eliminated the 112 residual terms left n-ary by seeded-operator inlining (CH4
   11.0 → 3.01 s on 1 thread), and enabling `factor_builder_bodies=True` on the
   production route cut C2H6 4-thread iteration time by **2.76×** and flattened the
   scaling ratio so no scaling defect remains.
5. **External symmetry folding (#9):** folding the order-4 `AAB_TRIPLES_GROUP`
   before factorization and symmetrizing once cut CH4 a further **1.5×**.
6. **Fixed-rank amplitude views (#11):** `ConstFixedRankView<N>` (`common.h`)
   replaced runtime-rank `initializer_list` indexing with compile-time rank-folded
   offsets, giving **5.1–6.1×** on 1 thread across the ladder (CH4 1.27 → **0.30 s**
   on 1 thread, **0.28 s** on 4 threads, against the hand-written **0.24 s**).
7. **GEMM lowering, BLAS, and sharded compilation:** large binary contractions
   lower to `cc_gemm_contract` (`src/post_hf/cc/gemm_contract.h`), routed through
   BLAS via `PLANCK_EIGEN_BLAS=ON` (default), and each generated TU is split by
   `python/ccgen/emit/shard.py` into ~1.4 MB shards compiled at `-O1` into
   `planck_cc_generated` (no single `-O1` mega-TU).

On the eight-rung RCCSDT ladder (CH4/STO-3G through H2O/6-31G* and C2H6/STO-3G),
at 4 threads the generated route now **beats the hand-written solver wall-clock on
7 of 8 rungs** (1.5–4.2× faster from HF/6-31G upward; 0.28 vs 0.24 s on CH4), and
on 1 thread sits at 1.4–2.3× per iteration with a nearly flat `o^0.38 · v^−0.32`
ratio. Alongside performance, A4 (`docs/CC_TENSOR_VALIDATION.md`) added checked
`std::expected` factories and boundary validation to the CC tensor layer without
slowing the unchecked hot accessors.

**Method, stated because it is the transferable part.** Two cost models built from
a census of the emitted C++ went **one for two**: contraction order was a real 3.6×,
loop fusion was a confident 32× prediction that measured at ~0 % — twice, including
after a later fix nearly doubled its Amdahl leverage. A twenty-minute `sample`
profile found redundant operator construction (#3), which neither model could see,
and disassembly of the hottest nest found runtime-rank amplitude indexing (#11).
The rank-3 investigation's rule — *profile and disassemble before modelling* — held
throughout.

---

## 11. The recurring failure mode

Five separate defects in this system converged, self-consistently, to a plausible
wrong number. None crashed; none failed to converge; each passed the gates in place
at the time. Reported together because the pattern is the transferable result:

| defect | symptom | why the gate passed |
|---|---|---|
| recognition dressing | Be `E_corr` 52 % short | structural gate on the rewrite, never a value gate |
| `SPIN_ADAPT=OFF` | `E_corr` ~4× wrong, `rms(res)`=1.9e-12 | no case pinned the flag; the one case above the backstop asserted the *hand-written* path |
| rank-4 single sector | CCSDTQ collapsed to CCSDT, 3e-6 short | the missing sector is a *converged* CCSDT answer |
| amplitude representation | −7.56e-05, converged cleanly | the tensor solver had no regression gate for its entire life |
| ERI symmetry table | 41/288 builders read the wrong block with a bogus sign | the value gate never emits C++, covers 27/142 doubles, and its fixture **antisymmetrizes `v`**, under which the invalid relation is *true* |

Three rules follow, each earned rather than assumed.

**A fixture with more symmetry than the real object cannot see a defect that abuses
symmetry.** This is the single most repeated cause here — it hid the exchange in
§6.3, produced 30 oracle false positives in §9.4, and let the 41/288 ERI defect
pass every symbolic check. Measured directly: 0/288 builders disagree on an
antisymmetrized fixture, 41/288 on a spatial one. A fixture must match the basis
whenever a check asserts a property *of the tensors* or compares against an
independent oracle.

**A structural gate cannot stand in for a value gate.** `tree_preserves_term`
checks leaf and index bookkeeping; `test_budgeted_rewrite_is_exact` compares a
factor `Counter`, blind to index order by construction. Both return `True` on a
malformed node, because they ask the question at term level while the defect lives
at node level. 47 green structural tests coexisted with 23/66 terms numerically
wrong.

**Comments document an invariant; only a test enforces one.** Two warning comments
already recorded that folding all eight ERI permutations caused a 52 % energy
defect that "passed every symbolic check". Neither prevented a *third* module from
carrying the bad set. The guard written afterwards found a fourth copy.

Three practical corollaries, each of which cost real time: verify a gate is
**falsifiable** before trusting a pass (mutation-test it — two vacuous gates in the
UCC effort were caught this way and not by review); **check the case runs the path
you think** (`kernels=hand-optimized` in a log means the hand-written path ran);
and when one component looks broken while a sibling sharing its code looks fine,
**compare them directly before investigating either** — a byte-level `cmp` of the
CCSDTQ and CCSDT bundles' shared manifolds excluded "the rank-3 kernel is wrong" in
one step, after an entire investigation had assumed it.

---

## 12. Limitations and open work

- **Rank-4 performance and threading.** Rank 4 has no point on the RCCSDT ladder,
  and on small Be/STO-3G (~12,000 short nests per iteration) OpenMP overhead makes
  4-thread rank 4 slower than 1-thread (1.75 s vs 1.50 s).
- **CCSD(T) and Λ-CC throughput.** Water dimer / cc-pVTZ CCSD(T) runs in ~33 s
  since `PLANCK_EIGEN_BLAS=ON` routed `cc_gemm_contract` to BLAS; moving one large
  product outside OpenMP loops and sharing builder combinations remain open
  (`docs/CCSD_T_SIZE_SCOPE.md`). A Λ iteration costs 2.7–3× a T iteration due to
  repeated sub-builder calls (`docs/CC_LAMBDA_SCOPE.md`).
- **UCC follow-ups** (`docs/CCGEN_UNRESTRICTED_CC.md`, `docs/CCGEN_UCC_ORBIT_FOLD.md`).
  Derived dressing and orbit folding landed for UCC, but `wick`-engine coverage
  for UCC, a dressed-vs-undressed UCC timing, the order-576 symmetrize pass on a
  larger system, and spin-resolved `tensor_symmetries` entries remain open.
- **ROHF-CC (`f_ov ≠ 0`).** Generated kernels assume canonical `f_ov = 0`;
  semicanonical ROHF-CCSD and ROHF-(T) wait on `canonical_fock=False` support and
  explicit RCC/UCC reference types (`docs/ROHF_CORRELATION_SCOPE.md`).
- **Rank ≥ 5 has no numeric oracle**, and rank-4 cumulativity (§9.2 part 4) is
  two-rank evidence; a proof for arbitrary rank is open.
- **Factorizer tie-breaking.** A canonical tie-break so factorization does not
  depend on term order remains open (`docs/CCGEN_RED_TESTS.md`).
- **Cross-operator sharing is out of scope.** Each operator's footprint and loops
  are shaped independently; optimal cross-term contraction scheduling is NP-hard in
  general.
- **Parallel generation is not equivalence-safe.** `parallel_workers > 1` produces a
  genuinely different equation set via two order-dependent defects (a
  non-spawn-safe C extension, and a partition-local pre-canonical merge). The
  default serial path is deterministic and correct; the parallel regression carries
  its root cause inline as an `expectedFailure`.
- **The memory-bound / loop-fusion hypothesis is refuted at reachable sizes.**
  Fusing 806 nests to 15 changed runtime by 0–3 % at three sizes spanning 7× in
  `t3`; consecutive nests hit the same cache lines. It remains untested only above
  L2 (cc-pVDZ-class systems).

---

## 13. Summary

`ccgen` demonstrates that arbitrary-order coupled-cluster kernels can be derived,
optimized, and shipped in production — backing `ccsd(t)`/`uccsd(t)`, rank 3/4+
RCC, arbitrary-order UCC, and Λ-CC / unrelaxed 1-RDM in `hartree-fock` and
`planck-mpi`. Four technical results stand beyond generation itself. A
diagrammatic derivation with a *solve-free* topological weight generates at ranks
no reference program could tabulate, ~200× faster than term algebra.
Contraction-path factorization **derives** the reused intermediates rather than
requiring them to be hand-seeded, and those intermediates obey a rank-locality
structure making the library cumulative across the CC hierarchy. Symbolic
transpose merging, all-binary emission, symmetry folding, `ConstFixedRankView<N>`,
GEMM/BLAS lowering, OpenMP threading, and sharded compilation eliminate the
generated-vs-hand-written gap — beating hand-written RCCSDT on 7 of 8 ladder rungs
at 4 threads. And B6 (`docs/CC_GENERATOR_MODES.md`) + A4
(`docs/CC_TENSOR_VALIDATION.md`) harden both the configuration contract and the
native tensor boundaries.

The fifth result is methodological, and this system produced it five times over:
**a gate whose fixture carries more symmetry than the real object cannot see a
defect that abuses symmetry**, and a structural check that passes is not evidence
that a value is preserved. Every correctness claim in this report is anchored to an
external oracle — PySCF, FCI, or a lower rank already pinned to one — because the
alternatives were tried and each of them held while the answer was wrong.

---

## Appendix: reproducibility

- **Generation:** `generate_cc_equations(method, engine="diagram"|"wick", canonical_fock=True)` (default `engine="diagram"`).
- **Spin adaptation & dressing (B6, `docs/CC_GENERATOR_MODES.md`):** spatial RCC
  is mandatory (`PLANCK_CC_SPIN_ADAPT=1` is a constant compile definition; `OFF`
  fails before `project()`); `PLANCK_CC_DRESS_OPERATORS=ON` (CLI `--dressing
  derived`, Python `dressing="derived"`) selects derived dressing. Recognized
  dressing and unadapted RCC are rejected before generation; historical
  reproduction uses `ccgen.reproduction.print_historical_cpp_planck`.
- **Factorization, threading, and sharding:** `python/ccgen/optimization/factorize.py`
  (`factorize_equations`, `EMIT_FINGERPRINTS = ()`, `factor_builder_bodies=True`,
  unconditional `merge_transposes`), `PLANCK_CC_OMP_COLLAPSE=3` (default),
  `PLANCK_EIGEN_BLAS=ON` (default), and `python/ccgen/emit/shard.py` (sharded
  into `planck_cc_generated` at `-O1`).
- **Build:** `make -j4` keeps peak compile memory near ~5 GB for sharded
  `planck_cc_generated` builds. Always set an explicit `CMAKE_BUILD_TYPE` — an
  empty one drops `-DNDEBUG` and re-enables the CC bounds asserts.
- **Tests:** `python/ccgen/tests/` (53 `test_*.py` modules) — including
  `test_factorize.py`, `test_factorize_value_preservation.py`,
  `test_factorize_all_binary.py`, `test_operator_identity.py`,
  `test_merged_call_sites.py`, `test_emitted_builder_matches_spec.py`,
  `test_eri_symmetry_tables.py`, `test_supported_configuration.py`,
  `test_diagram.py`, `test_spin.py`, `test_ucc_vs_pyscf.py`,
  `test_lambda_equations.py`, `test_ccsd_t_vs_pyscf.py`, and
  `test_reference_vs_pyscf.py` (PySCF lives in `tests/pyscf/.venv`, not the
  system Python).

### Source documents synthesized

| doc | contributes |
|---|---|
| `CCGEN_GENERATION_AND_VALIDATION.md` | §3, §4 |
| `CCGEN_DIAGRAM_REPRESENTATION.md` | §3 |
| `CCGEN_KERNEL_WIRING.md`, `CC_GENERATOR_MODES.md` | §5.2 |
| `CCGEN_SPIN_ADAPTATION.md`, `CCGEN_SPIN_ADAPTER_CONTRACT.md` | §6 |
| `CCGEN_SPIN_ADAPT_DEFAULT.md` | §5.2, §11 |
| `CCGEN_CCSDTQ_MULTISECTOR.md` | §7 |
| `CCGEN_UNRESTRICTED_CC.md`, `CCGEN_UCC_ERI_ANTISYMMETRY.md`, `CCGEN_UCC_NUMERIC_VALIDATION.md`, `CCGEN_GCC_TO_UCC_BRIDGE.md`, `CCGEN_UCC_ORBIT_FOLD.md` | §6.4, §8 |
| `CCGEN_HIGHER_OPERATOR_REUSE.md` | §9.1, §9.2 |
| `CCGEN_TWO_DRESSING_ROUTES.md`, `CCGEN_DRESSING_AND_SPIN_ADAPTATION.md` | §9.3 |
| `CCGEN_OPERATOR_IDENTITY_AND_REUSE.md`, `CCGEN_GENERATED_CC_COST.md` | §9.4 |
| `CCGEN_INTERMEDIATE_MEMORY_LOCALITY.md` | §9.5 |
| `CCGEN_GENERATED_CC_COST.md`, `CCSD_T_SIZE_SCOPE.md`, `CC_LAMBDA_SCOPE.md`, `CC_TENSOR_VALIDATION.md` | §10 |
| `CCGEN_WIRING_THE_DERIVATION_ROUTE.md` | §2, §9.3, §10.3, §11 |
| `CCGEN_RANK3_KERNEL_AND_SOLVER.md`, `CCGEN_GENERATED_CC_COST.md` | §10.4, §11 |
| `CCGEN_TEACHING_GUIDE.md` | §2 |

### Key references

- Kállay & Surján, *J. Chem. Phys.* **113**, 1359 (2000); **115**, 2945 (2001) — diagram integer strings.
- Crawford & Schaefer, *Rev. Comput. Chem.* **14**, 33 (2000) — oriented-loop sign.
- Stanton & Gauss, *J. Chem. Phys.* **94**, 4334 (1991) — dressed CCSD intermediates.
