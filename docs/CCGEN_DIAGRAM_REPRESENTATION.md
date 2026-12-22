# ccgen Diagram-Based CC Kernel Generation Pipeline

Canonical status now lives in:

- `vault/Status/Completion.md`
- `vault/Status/Open Work.md`

This file answers a narrower architecture question:

**Given a CC method name (`ccsd`, `ccsdt`, …), how does ccgen turn it into a correctly-scaled, dressed C++ kernel that Planck can run — and why is the pipeline shaped the way it is?**

## Short answer

Everything below is either landed or has its rationale pinned to a measured
result. A diagram front-end (Kállay–Surján integer strings) replaces Wick
term enumeration as the default engine (`engine="diagram"`), killing
term-explosion waste and generating CCSDTQ in ~3.0 s against ~615 s.
Downstream, spin adaptation maps the canonical spin-orbital residual to
spatial RCC or spin-blocked UCC, and **derived dressing**
(`optimization/factorize.py` + `optimization/operator_identity.py`) then
factorizes each adapted term into a minimum-FLOP-exponent binary contraction
tree, merges transpose-equivalent derived operators symbolically, and emits
factored builder functions alongside the residual kernels. The earlier
hand-seeded recognition-dressing route (`optimization/dressing.py`) did not
compose with spin adaptation and is retired (`CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`,
`CCGEN_TWO_DRESSING_ROUTES.md`, `CC_GENERATOR_MODES.md`).

```
method name
  │
  ▼  enumerate_diagrams(ranks, bra_level)          [diagram.py]
diagrams  ── canonical by construction, no term explosion
  │
  ▼  diagram_representative + diagram_signed_weight [diagram.py]
raw residual  ── dict[str, list[AlgebraTerm]], weight from topology alone
  │
  ▼  canonical_fock=True                            [generate.py]
canonical raw  ── f_ov terms dropped (Planck feeds only canonical Fock)
  │
  ▼  spin-adapt (RCC / UCC)                         [spin.py]
adapted residual  ── spatial RCC or spin-blocked UCC terms
  │
  ▼  derived dressing (factorize + merge)           [optimization/factorize.py,
                                                     optimization/operator_identity.py]
factorized equation  ── binary contraction trees + merged W_* builders
  │
  ▼  emit + shard                                   [emit/planck_tensor_cpp.py,
                                                     emit/shard.py]
sharded C++ TUs  ── build_W_* builders + threaded kernels in planck_cc_generated
```

The seam is `dict[str, list[AlgebraTerm]]`: the enumeration front-end
produces it, everything downstream consumes it. That is what lets the
front-end be swapped (Wick ↔ diagram) without touching the consume/transform
half.

## Where the logic lives

- `python/ccgen/diagram.py` — `enumerate_diagrams`, `diagram_representative`, `diagram_signed_weight`
- `python/ccgen/generate.py` — `generate_cc_equations` (`engine="diagram"` default), `canonical_fock=True` handling, `print_cpp_planck`
- `python/ccgen/configuration.py` — `validate_planck_configuration` (enforces supported RCC/UCC and dressing modes)
- `python/ccgen/spin.py` — spin-adaptation layer (spatial RCC and spin-blocked UCC)
- `python/ccgen/optimization/factorize.py` — `factorize_equations`, `manifold_operators_with_plan`, `factored_builder_steps`, `EMIT_FINGERPRINTS`
- `python/ccgen/optimization/operator_identity.py` — `symbolic_transpose`, `merge_plan`
- `python/ccgen/emit/planck_tensor_cpp.py` — `_emit_intermediate_builder`, fixed-rank views, GEMM lowering, OpenMP pragmas
- `python/ccgen/emit/shard.py` — header + per-shard TU splitter for `planck_cc_generated`
- `src/post_hf/cc/common.cpp` — `build_rhf_reference` / `build_uhf_reference` (the canonical-Fock invariant this pipeline depends on)
- `python/ccgen/tests/test_diagram.py`, `test_reference_vs_pyscf.py`, `test_factorize.py`, `test_factorize_value_preservation.py`, `test_operator_identity.py`, `test_dressing_derived.py`

| layer | modules | status under the diagram front-end |
|---|---|---|
| enumeration | `hamiltonian`, `cluster`, `wick`, `project`, `algebra` | `diagram.py` is default; `wick.py` retained as independent reference |
| dedup / canonicalize | `canonicalize.py` | mostly retired for diagram enumeration (canonical by construction) |
| spin adaptation | `spin.py` | runs before derived dressing (mandatory for RCC; opt-in for UCC) |
| optimization / derived dressing | `optimization/factorize.py`, `optimization/operator_identity.py`, `optimization/permutation.py` | production derived dressing, transpose merging, symmetry folding |
| retired recognition dressing | `optimization/dressing.py`, `optimization/dressed_equation.py`, `optimization/tau.py` | retired; reachable only via `ccgen.reproduction.print_historical_cpp_planck` |
| lowering / IR / emit | `lowering/*`, `tensor_ir`, `emit/*` | unchanged seam; emits sharded, threaded, fixed-rank-view + GEMM kernels |

## What invariants matter

### 1. No diagram gate may pin to `generate_cc_equations` as its own oracle

The Wick term-path generator is the code the diagram front-end was built to
replace and cross-check, not a trusted reference. Every gate must pin to
PySCF (via the repo-root `tests/pyscf/.venv`) or to pure topology.

Design rule:

- New diagram-path gates go in `tests/test_diagram.py` (fast, topology-based)
  or `tests/test_reference_vs_pyscf.py` (numeric); never assert equality
  against `generate_cc_equations`'s own output as ground truth.

### 2. The diagram weight must stay solve-free

`diagram_signed_weight(ds, h_rank) = structural_sign · diagram_magnitude` is
computed from the diagram's topology alone — no PySCF solve, no stored
table, no generator — and reproduces all 30 PySCF-solved CCSD-doubles signed
weights.

- **Magnitude:** `|w| = equivalent_vertex_factor / 2^(equivalent_line_pairs + external_pairs)`
  - `equivalent_line_pairs`: summed lines sharing both endpoints + species.
  - `equivalent_vertex_factor`: `∏ 1/n_v!` over identical operators with the
    same internal connection signature (NOT a naive `1/n!` over all
    same-rank vertices).
  - `external_pair_factor`: `2^p`, `p` = same-species external-line pairs,
    counted per amplitude and on the Hamiltonian vertex (the
    bare-antisymmetric storage convention).
- **Sign:** `crossing_parity · (-1)^l · (-1 if the Fock line contracts a hole)`
  - `(-1)^l` from `directed_loops` (Crawford oriented-loop count).
  - `crossing_parity`: +1 if the open directed loops pair the
    doubles-externals identity `(i↔a, j↔b)`, −1 if crossed.
  - The Fock factor is genuinely species-dependent (−1 iff the one-body line
    is a hole).

Design rule:

- A weight rule that needs a per-rank solve caps the generator at whatever
  rank PySCF can solve. Any future weight-rule change must stay derivable
  from topology alone, or arbitrary-rank generation regresses silently.

### 3. Every Planck CC kernel receives a canonical Fock reference by construction

Verified in the C++ tree: `f_ov = 0` identically, `f_oo`/`f_vv` diagonal, for
every CC reference. All CC references route through `build_rhf_reference` /
`build_uhf_reference` (`src/post_hf/cc/common.cpp`) — RHF/UHF only; ROHF is
FCI/CASSCF-only and is rejected from the CC path. No Brueckner /
semicanonical / external-Fock entry point exists.
`build_canonical_rhf_cc_reference` sets `f_ov(i,a) = (Cᵀ F C)(i, n_occ+a)`
where `C` diagonalizes `F` (the converged SCF), so `f_ov = 0` to convergence.

This dissolves an otherwise-hard question: any dispute over the coefficient
of an `f_ov` term (e.g. the general-Fock Fmi `f·t1` coefficient) is moot,
because Planck never evaluates it. The canonical builder is the validation
boundary; a general-Fock oracle is not needed.

Design rule:

- `generate_cc_equations(..., canonical_fock=True)` must keep dropping
  `f_ov`-bearing terms at generation time (impl `_drops_under_canonical_fock`),
  and `generate_ccsdt_cpp.py --canonical-fock` must keep stripping `f_ov`
  from the emitted kernel. Do not chase a coefficient on a term that never
  evaluates at runtime.

### 4. Intermediates are derived by contraction-tree factorization, not recognized from hand-seeded patterns

Dressing factors multi-tensor residuals into binary intermediates so
contraction cost drops from n-ary `o⁵v⁵` down to optimal binary scaling
(e.g. `o³v⁴` for `t2·t3·v` when `t3·v` is contracted first). Two approaches
were built and compared (`CCGEN_TWO_DRESSING_ROUTES.md`):

- **Retired recognition dressing** (`optimization/dressing.py`) matched six
  hand-seeded spin-orbital Stanton–Gauss operators and subtracted their
  expansion footprints from the residual. While exact in GCC, its subtraction
  did not compose with spin adaptation (giving Be/STO-3G CCSDTQ `E_corr` 52 %
  short in compiled Planck binaries; `CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`).
  Production CMake and Python entry points now reject `dressing="recognized"`
  and `dress_operators=True` / `--dress-operators` before equation generation
  (`CC_GENERATOR_MODES.md`).
- **Live derived dressing** (`optimization/factorize.py` +
  `optimization/operator_identity.py`) searches all binary association orders
  for each term (`best_contraction_tree_full`), selects the
  minimum-peak-exponent tree, and materializes every internal node as a
  derived `W_*` operator (`EMIT_FINGERPRINTS = ()` ensures no sub-contraction
  is left n-ary by seeded-operator inlining). Each derived operator's name
  encodes its full contraction shape, and `symbolic_transpose` / `merge_plan`
  in `operator_identity.py` symbolically merges transpose-equivalent builders
  so distinct contractions never collide while transpose-equivalent ones share
  one array.

Design rule:

- Use `--dressing derived` (`dressing="derived"` in Python,
  `-DPLANCK_CC_DRESS_OPERATORS=ON` in CMake). Do not resurrect exact-cover or
  hand-seeded recognition dressing on the production path.
- Keep `EMIT_FINGERPRINTS = ()` for production emission and
  `factor_builder_bodies=True` so both residual terms and builder bodies are
  binary contractions.
- Fold only sign-preserving symmetries in `operator_identity.py`; never fold
  odd ERI permutations that hold only up to a minus sign.

### 5. Spin-adapt first, then derive intermediates in the target basis

In the live pipeline, spin adaptation (`spin.py`) runs **before** derived
dressing (`GCC → canonical_fock → spin-adapt → derived dressing → emit`),
reversing the retired recognition route's order:

1. **Layout consistency by construction.** Derived dressing builds each
   `W_*` intermediate directly from the terms that reach it. Running it after
   spin adaptation means every derived operator's block layout, index spaces,
   and ERI conventions already match the spatial RCC or spin-blocked UCC
   basis that the C++ emitter targets.
2. **Exact value preservation in the adapted basis.** Because derived
   dressing re-associates each adapted term into a binary tree without
   subtracting a hand-seeded GCC footprint, it preserves the adapted residual
   value identically (0 disagreements across GCC and spatial `ccsd`, `ccsdt`,
   and `ccsdtq` at 2,536 quadruple terms).
3. **Symmetry folding composes cleanly before factorization.** External
   symmetry folding (`fold_external_symmetry` in
   `optimization/permutation.py`, e.g. `AAB_TRIPLES_GROUP` for spatial
   triples) runs after spin adaptation and before factorization, so no
   builder is ever emitted for a folded-away term.

Design rule:

- Never run derived dressing on GCC terms and then spin-adapt the resulting
  `W_*` builders — that declares one layout and builds another.
- Gate every new dressing or symmetry-folding pass with a numeric value test
  in the target (spatial or spin-blocked) basis, using a fixture with only
  the real basis symmetries (not antisymmetrized spin-orbital tensors).

## What was built

1. **Diagram front-end** (`diagram.py`). `enumerate_diagrams`,
   `diagram_representative`, and `diagram_signed_weight` reproduce the Wick
   engine's residuals exactly and scale where term algebra does not (CCSDTQ
   generation: 3.0 s vs 615 s; 78× fewer intermediate terms at CCSDT).
   `engine="diagram"` is the default in `generate_cc_equations` and CMake
   (`PLANCK_CC_ENGINE="diagram"`).
2. **Spin adaptation** (`spin.py`). Maps canonical GCC equations to spatial
   RCC (mandatory in production CMake and `print_cpp_planck`) or spin-blocked
   UCC (`-DPLANCK_CC_UCC=ON` / `ucc=True`), including multi-sector rank ≥ 4
   amplitudes (`t4` and `t4_aaabaaab`).
3. **Derived dressing + transpose merging** (`optimization/factorize.py`,
   `optimization/operator_identity.py`). `factorize_equations` with
   `EMIT_FINGERPRINTS = ()`, `factor_builder_bodies=True`, and unconditional
   `merge_transposes` (via `manifold_operators_with_plan` and `merge_plan`)
   turns every residual term and builder body into binary contractions,
   merging transpose-equivalent builders symbolically (e.g. `ccsdt` 288 → 91
   builders, `ccsdtq` 1615 → 239 before `EMIT_FINGERPRINTS = ()`; 104 spatial
   `ccsdt` builders with all terms binary).
4. **Emitter + sharded compilation** (`emit/planck_tensor_cpp.py`,
   `emit/shard.py`). `print_cpp_planck(..., dressing="derived")` (CLI
   `--dressing derived`, CMake `-DPLANCK_CC_DRESS_OPERATORS=ON`; rank-2 and
   Λ/density kernels always use derived dressing) emits per-kernel `<kernel>_ops`
   structs so each operator is built once per residual call, binds amplitudes
   through `ConstFixedRankView<N>`, lowers large contractions to
   `cc_gemm_contract` (Eigen/BLAS), emits `#pragma omp parallel for
   collapse(3)` on residual and builder nests (`PLANCK_CC_OMP_COLLAPSE=3`),
   and splits large TUs into shards compiled into `planck_cc_generated`.

## Validation strategy that should remain in place

- `tests/test_diagram.py` (fast, topology-based diagram gates) and
  `tests/test_reference_vs_pyscf.py` (numeric, PySCF-anchored) — never
  `generate_cc_equations` as an oracle.
- `test_factorize.py`, `test_factorize_value_preservation.py`,
  `test_factorize_all_binary.py`, `test_operator_identity.py`,
  `test_merged_call_sites.py`, `test_emitted_builder_matches_spec.py`, and
  `test_chunked_kernel_builds_once.py` — value preservation, all-binary
  emission, transpose-merge equivalence, and single-build guarantees across
  ranks 2–4.
- `test_supported_configuration.py` — enforces rejection of retired
  recognition dressing (`dressing="recognized"`, `dress_operators=True`,
  `--dress-operators`) and unadapted RCC before equation generation.
- **Compiled binary energy gates.** End-to-end Planck regression cases
  (`ch4_rccsdt_generated_sto3g`, `lih_rccsdt_generated_sto3g`,
  `be_rccsdtq_sto3g`, `water_rccsd_t_sto3g`, `b_ucc{2,3,4}_sto3g`,
  `oh_uccsd_t_631g`) verify compiled energies against PySCF and FCI
  (`CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`, `CCGEN_GENERATED_CC_COST.md`).

## What NOT to do

- **Do not rewrite the enumeration/weight from scratch.** The verified,
  correct work — enumeration, assembly, and especially the structural
  weight rule — is not something a rewrite improves. The weight rule is a
  property of the physics, not the code; a rewrite inherits it unchanged
  and re-derives the same encoding against the same oracles.
- **Do not re-run the following ruled-out approaches** (measured):
  - **Uniform-orbit invariance.** ccgen's doubles residual is the direct
    projection `⟨Φ|H̄|0⟩`, NOT a materialized antisymmetric `P(ij)P(ab)`
    orbit; a diagram maps to a set of distinct arrangements each with its
    own coefficient (13/15 `t1·t2·v` pairs are non-proportional). "Probe A
    invariance holds" was measured against a fabricated antisymmetric
    target — retracted.
  - **Emitting a stored per-diagram weight × orbit as terms.** Hits the
    ragged-split/convention wall (the `t1·t1·t2·v` over-count is
    sub-diagram; a per-diagram rescale is a no-op). The table is a correct
    *tensor* oracle, not a drop-in term weight.
  - **Sign as a scalar loop/hole count.** The sign convention delta is NOT
    any loop/hole count (`(-1)^h`, `(-1)^l`, `(-1)^(h+l)`,
    `(-1)^open/closed`, inversion parity all ≤ 21/30) and NOT fixable by
    external relabel. The resolution was the crossing parity of the open
    loops' external endpoints + the Fock species factor.
  - **t1·t2 merge fixes** (post-projection rename, `>1` collision
    exclusion, rename-before-canonicalize) all fail the whole-residual
    GCCSD gate — the fix must co-design the merge key and projection
    relabel, not a post-hoc pass.
  - **Exact-cover or hand-seeded recognition dressing on the production path.**
    Exact cover over flat terms reached only 20/70 fragments, and diagram
    recognition of hand-seeded GCC operators failed to compose with spin
    adaptation (52 % short on Be/STO-3G). Superseded by post-adaptation
    derived dressing (`factorize.py` + `operator_identity.py`).
  - **Chasing the Fmi `f·t1` coefficient ½→1.** Contradicts the textbook
    (Fmi `f·t1` = ½) and rests on an `f_ov` term that is runtime-zero in
    Planck. Not a fix — the term never evaluates.
  - **ccgen parallel generation** (`parallel_workers>1`) is not
    equivalence-safe (spawn-unsafe `_wickaccel`, partition-local raw
    merge). Serial is deterministic and correct; parallel stays opt-in.
    Unrelated to the diagram work.

## References

- Kállay & Surján, *J. Chem. Phys.* **115**, 2945 (2001) — diagram integer strings.
- Crawford & Schaefer, *Rev. Comput. Chem.* **14**, 33 (2000) — oriented-loop sign.
- Stanton & Gauss, *J. Chem. Phys.* **94**, 4334 (1991) — the dressed CCSD intermediates (Fae/Fmi/Fme, Wmnij/Wabef/Wmbej).
