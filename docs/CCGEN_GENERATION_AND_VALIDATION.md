# ccgen Equation Generation and Validation

Deeper design of the diagram front end lives in
`docs/CCGEN_DIAGRAM_REPRESENTATION.md`.

This file answers a narrower architecture question:

**How does ccgen generate coupled-cluster equations, and how do we know they are correct?**

## Short answer

ccgen has two independent generation engines — `diagram` (canonical Kállay–Surján diagrams with
solve-free weights, the **default**) and `wick` (BCH expansion + Wick contraction, retained as an
independent reference) — that produce the same residual tensors from different term-level
representations. Correctness is established not against a per-term oracle (none exists for
arbitrary-order spin-orbital CC) but through a reduction + FCI + energy chain: CCSD matches PySCF
`gccsd.update_amps` to machine precision, CCSDT and CCSDTQ solved to convergence reach FCI, and the
two engines agree with each other at the residual and emitted-kernel level.

## Where the logic lives

- `python/ccgen/generate.py`
- `python/ccgen/algebra.py`, `python/ccgen/wick.py`, `python/ccgen/project.py` (wick path)
- `python/ccgen/diagram.py` (diagram path)
- `python/ccgen/tests/test_reference_vs_pyscf.py` (pyscf venv)
- `python/ccgen/tests/test_regressions.py`

## The two generation engines

`generate_cc_equations(method, engine="diagram"|"wick")` returns
`{manifold: [AlgebraTerm]}`. Both engines produce the same equations; `diagram`
is the default in both `python/ccgen/generate.py` and CMake
(`PLANCK_CC_ENGINE="diagram"`).

- **diagram** (default) — enumerate canonical Kállay–Surján diagrams, give each a
  solve-free weight, expand each into its signed term orbit, add the bare
  Hamiltonian term, then run the same canonicalize/merge as wick. No BCH, no Wick
  contraction (~205× faster at CCSDTQ: ~3 s vs ~615 s).
- **wick** (opt-in reference) — BCH-expand the similarity-transformed Hamiltonian,
  project onto each excitation manifold, canonicalize, merge. The textbook
  term-algebra path.

Both feed the unchanged downstream (canonicalize, IR, lowering, emitters). The
shared types they both depend on live in `project.py`.

## What invariants matter

### 1. The two engines are compared by residual, not by term multiset

The engines emit different term multisets — wick keeps `t1·t1·v` as two `±½`
terms, diagram merges them to one — but the same residual tensor. The only
difference is how repeated-factor terms split, an exchange-symmetry
representational choice that lowers and emits to the same runtime accumulation.

So equivalence is checked at the residual level (per-manifold arrays agree) and
at the emitted-kernel level (the einsum-emitted `E`/`R1`/`R2` agree in value and
in index layout), never by comparing term lists. Making the diagram terms
`free_indices` occ-first is what aligns the emitted layout with wick.

Design rule:

- Never compare the two engines' term lists directly. Compare residual tensors and emitted-kernel
  output.

### 2. No generation gate is pinned to `generate_cc_equations` itself

There is no per-term CCSDT oracle to diff against: PySCF ships no spin-orbital
`gccsdt`, only spin-adapted `rccsdt`/`uccsdt` and the perturbative `(T)`. So
ccgen is validated the way MRCC/CFOUR validate arbitrary order:

- the full CCSD residual matches PySCF `gccsd.update_amps`,
- CCSDT singles/doubles with `T3 = 0` reduce exactly to the validated CCSD,
- generated CCSDT solved to convergence reaches FCI on a 3-electron system,
- generated CCSDTQ solved to convergence reaches FCI on a 4-electron system
  (the diagram engine, `1.1e-12`),
- the diagram engine reproduces both the wick residual and the FCI energy.

Design rule:

- The generator is never its own oracle. Every gate pins to PySCF, to FCI, or to a lower rank
  already pinned to PySCF.

### 3. `diagram` is the default engine; `wick` stays as an independent reference

`engine="diagram"` is the default in `generate_cc_equations` and CMake
(`PLANCK_CC_ENGINE="diagram"`), backed by the residual- and emitted-kernel
equivalence gates against `wick` and the PySCF/FCI validation ladder. `wick`
remains available as an opt-in independent reference engine for cross-checks, and
`project.py` holds the shared `AlgebraTerm` and manifold types both engines use.

## What was found

1. **The "raw-generation weight bug" was retracted.** Earlier notes documented a ~2–3% error in
   ccgen's CCSD `t1·t2`-mixing doubles terms. That was an artifact, not a defect. The old gate
   compared ccgen to a hand-transcribed *dressed* (Stanton–Gauss) reference on random *off-shell*
   amplitudes, where the raw projection and the dressed form need not agree term-by-term. On real
   amplitudes both match PySCF, and the full ccgen residual matches `update_amps` to machine
   precision. Two genuine fixes from that investigation stand: canonical-Fock mode (drops the
   identically-zero `f_ov` terms) and adding `is_dummy` to the canonicalization key (recovered
   falsely-zeroed terms). The `w0`/`w1`/`w2` test scaffolding predates the retraction and analyzes
   the non-bug; its "over-count" framing is historical.
2. **Generator correctness is directly load-bearing in production.** Every default Planck build
   compiles generated rank-2+ kernels into the sharded `planck_cc_generated` library linked into
   `hartree-fock` and `planck-mpi` (rank-2 spatial RCCSD backing `ccsd(t)` and `cc2`, plus Λ-CC
   and unrelaxed 1-RDM kernels; rank-3 behind `-DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON`, ranks ≥ 4
   behind `PLANCK_CC_MAXORDER`, and UCC/UCCSD(T) behind `-DPLANCK_CC_UCC=ON`). Spatial spin
   adaptation is mandatory for RCC (`CC_GENERATOR_MODES.md`), hand-seeded recognition dressing is
   retired (`CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`), and **derived dressing**
   (`--dressing derived` / `PLANCK_CC_DRESS_OPERATORS=ON`, always on for rank 2 and Λ/density)
   is wired end to end with unconditional transpose merging, `EMIT_FINGERPRINTS = ()`, factored
   builder bodies, `ConstFixedRankView<N>` amplitude reads, `cc_gemm_contract` GEMM/BLAS lowering,
   and default-on OpenMP (`PLANCK_CC_OMP_COLLAPSE=3`). Those fixes closed the generated-vs-hand-written
   cost gap: on CH4/STO-3G generated RCCSDT runs in 0.30 s (1 thread) / 0.28 s (4 threads) vs
   0.24 s hand-written, and at 4 threads beats the hand-written solver on 7 of 8 ladder rungs
   (`CCGEN_GENERATED_CC_COST.md`). Generator correctness — which this document establishes through
   CCSDTQ — is therefore directly load-bearing for production energies and properties.

## Validation strategy that should remain in place

- `python/ccgen/tests/test_reference_vs_pyscf.py` — CCSD residual vs PySCF `gccsd.update_amps`
- `python/ccgen/tests/test_regressions.py`
- CCSDT singles/doubles with `T3 = 0` reducing exactly to validated CCSD
- Generated CCSDT solved to convergence reaching FCI on a 3-electron system
- Generated CCSDTQ solved to convergence reaching FCI on a 4-electron system (diagram engine,
  `1.1e-12`)
- Cross-checking the diagram engine against both the wick residual and the FCI energy
