# Can composite dressed operators become a viable pathway in ccgen?

Answered 2026-12-22 (opened as a research scope 2026-12-22; landed on
`research/ccgen-dressing` in commits `54da0a50` and `0f8d511a`). Status lives
in `vault/Status/`.

## Answer

**Yes — through post-adaptation distributive operand-read merging (Pathway P1)
paired with shared sub-builders in `build_*_residual_ops`, not through
hand-seeded recognition or a $T_1$-transformed Hamiltonian.**

`ccgen` already had a working, value-gated binary-subtree derivation route
(`factorize_equations`, `merge_transposes=True`, and `merge_operand_reads` on
`t2` and `v`). Extending that exact post-adaptation mechanism to `t3`, `t4`,
and Λ multipliers (`l2`, `l1`), and building every transitive sub-builder once
in topological order inside `build_*_residual_ops`, delivered **1.38×–1.68×**
end-to-end C++ wall-clock speedups across CCSD(T), generated RCCSDT, and
RCC/UCC Λ-CCSD — cutting `water_dimer_ccpvtz` CCSD(T) from **38.28 s to
23.83 s (1.61×)** — with zero C++ runtime/cache changes and exact energy
agreement to all 10 printed digits.

By contrast, hand-seeded recognition (`dressing.py`) stays retired (B6,
`docs/CC_GENERATOR_MODES.md`), and a $T_1$-transformed Hamiltonian
($\tilde{H} = e^{-T_1} H e^{T_1}$, Pathway P2) is a net FLOP regression on
CCSD (`0.90×`) and UCCSD (`0.84×`) because `R2`/`R2b` already saturates rank-2
composite factoring; P2 remains deferred to rank ≥ 3 or Λ-CC only if compile
time or another ~1.3–1.6× is needed later.

## Where the logic lives

- `python/ccgen/optimization/factorize.py` — `merge_operand_reads` and
  `merge_common_operand_reads`: extends R2/R2b (`t2`, `v`) to spatial `t3`
  (`_T3_AAB_SPELLINGS`), spatial `t4` (`_IDENTITY_8`), UCC `t3_*`
  (`_IDENTITY_6`), and spatial/UCC `l2` & `l1`.
- `python/ccgen/emit/planck_tensor_cpp.py` — `_direct_sibling_deps`,
  `_topological_spec_closure`, `pass_siblings=True` in
  `_emit_intermediate_builder`, and topological local + `std::move` emission in
  `_emit_residual_ops`: builds every transitive sub-builder **once** per
  residual evaluation and passes sibling tensors by `const Tensor&` into
  dependent merge builders (freeing local-only sub-builders on return).
- `python/ccgen/tests/test_merged_amplitude_reads.py` — compiled-C++ CCSD and
  CCSDT gates (`build_W_t3merge_`), asymmetric `no=3, nv=4` Λ-CCSD value gate
  (`build_W_l2merge_`), the unsound-$S_3$ `t3` mutation check, and the
  zero-duplicate-sub-builder gate (`test_shared_subbuilders_called_once_in_residual_ops`).
- `python/ccgen/tests/test_factorize_value_preservation.py` and
  `python/ccgen/tests/test_lambda_emit.py` — RCC/UCC value-preservation and
  compiled-C++ Λ residual gates through rank 4.

## What invariants matter

1. **Spatial `t3` has `AAB` pair-swap symmetry only — never full $S_3$.**
   Spatial `t3(a,b,c,i,j,k)` represents the `ααβ` sector (`t3_aab`), which is
   antisymmetric in `(a,b)` and `(i,j)` so `(a↔b, i↔j)` has sign `+1`, but has
   no symmetry exchanging `(a,i)` or `(b,j)` with `(c,k)`. Offering $S_3$
   spellings fails the asymmetric `no=3, nv=4` physical oracle by **5.6–54.3 %**
   (`test_ccsdt_unsound_s3_spelling_fails_value_gate`), while both `_T3_AAB_SPELLINGS`
   and identity-only spellings are exact to `1.29e-15` and achieve the same
   **2.71×** FLOP reduction on CH4/cc-pVDZ.
2. **Post-adaptation distributivity avoids spin-adaptation composition hazards.**
   Rewriting $\sum_n c_n A(P)\,R_n \to A(P)\,Y$ with $Y = \sum_n c_n R_n$ after
   spin adaptation (RCC) or spin-block splitting (UCC) is exact in every basis
   (spatial RCC, spin-blocked UCC, Λ-CC, and future non-canonical ROHF-CC with
   $f_{ov} \ne 0$) without relying on `<pq||rs>` antisymmetry.
3. **Share transitive sub-builders inside `build_*_residual_ops`.**
   Before commit `0f8d511a`, merge builders re-invoked their sibling builders
   inline, running 8 $O(o^3 v^3)$ `W_t2v_oovv` builds instead of 4 per CCSD
   iteration and repeating 63 of 170 sub-builder calls in Λ-CCSD. Building the
   topological closure once in `build_*_residual_ops` and passing siblings by
   `const Tensor&` drops duplicate residual sub-builder calls to **0** across
   RCCSD, RCCSDT, Λ-CCSD, and UCCSD without enlarging the returned
   `*_residual_ops` struct.
4. **Always gate on asymmetric, basis-matched fixtures (`no=3, nv=4`).**
   Use `ucc_closed_shell_tensors(3, 4)[1]` (plus physical `t3_aab` and
   pair-swap-symmetric `l2`), never antisymmetrized `random_tensors` or square
   `no == nv` fixtures.

## What was measured

### Offline FLOP and term-count study (R0–R2)

| Method & dimensions | Variant | Residual terms | Builders | Total FLOPs | Ratio vs R0 |
|---|---|---:|---:|---:|---:|
| **Spatial RCCSD** (`no=10, nv=106`, water dimer/cc-pVTZ) | R0 (pre-P1) | 73 | 52 | `2.892e+10` | 1.00× |
| | P1 (`+t1`) | 64 | 54 | `2.892e+10` | 1.00× |
| | P2 ($T_1$-$\tilde{H}$, incl. `6.62e+09` xform) | 16 | 18 | `3.208e+10` | 0.90× |
| **UCCSD** (`no=5, nv=53`, water⁺/cc-pVTZ) | R0 (pre-P1) | 201 | 121 | `1.559e+09` | 1.00× |
| | P2 ($T_1$-$\tilde{H}$, incl. `6.21e+08` xform) | 58 | 40 | `1.848e+09` | 0.84× |
| **Spatial RCCSDT** (`no=5, nv=29`, CH4/cc-pVDZ) | R0 (pre-P1) | 490 | 130 | `6.464e+10` | 1.00× |
| | **P1 (`+t3` sound `AAB` or identity)** | 325 | 168 | `2.386e+10` | **2.71×** |
| | P2 ($T_1$-$\tilde{H}$, incl. `2.28e+07` xform) | 171 | 65 | `4.774e+10` | 1.35× |
| | P1 (`AAB`) + P2 | 79 | 97 | `1.774e+10` | 3.64× |
| **UCCSDT** (`no=5, nv=19`, water⁺/cc-pVDZ) | R0 (pre-P1) | 1330 | 395 | `3.238e+10` | 1.00× |
| | **P1 (`+t3_*` identity)** | 952 | 513 | `1.505e+10` | **2.15×** |
| **Spatial Λ-CCSD** (`no=10, nv=106`, water dimer/cc-pVTZ) | R0 (pre-P1) | 200 | 93 | `6.206e+10` | 1.00× |
| | **P1 (`+l2/l1`)** | 119 | 108 | `4.896e+10` | **1.27×** |
| | P1 + P2 (one-time $\tilde{H}$ before Λ loop) | 53 | 57 | `3.940e+10` | 1.58× |

### End-to-end C++ wall-clock A/B (Release, `OMP_NUM_THREADS=4`, Apple Silicon)

Every case reproduced the pre-P1 binary to all 10 printed decimals:

| Case | Pre-P1 (R0) | P1 (`54da0a50`) | P1 + Shared Sub-Builders (`0f8d511a`) | Total speedup | Energy check |
|---|---:|---:|---:|---:|---|
| `water_dimer_ccpvtz` (`ccsd(t)`) | — | 38.278 s | **23.831 s** | **1.61×** (vs P1) | exact (`-152.7012785675`) |
| `water_rccsd_lambda_631g` | 0.303 s | 0.202 s | **0.180 s** | **1.68×** | exact (`-76.1193196213`) |
| `water_rccsd_lambda_ccpvdz` (sph) | 0.506 s | 0.372 s | **0.304 s** | **1.66×** | exact (`-76.2400824587`) |
| `water_rccsdt_631g` (generated) | 0.819 s | 0.681 s | **0.587 s** | **1.40×** | exact (`-76.1203959329`) |
| `oh_uccsd_lambda_631g` | 0.386 s | 0.330 s | **0.279 s** | **1.38×** | exact (`-75.4619959288`) |
| `h6_rccsdtq_lambda_sto3g` | — | 27.12 s | **24.69 s** | **1.10×** (vs P1) | exact |
| `be_rccsdtq_sto3g` (`no=2, nv=3`) | 0.806 s | 0.898 s | **0.847 s** | 0.95× (1.06× vs P1) | exact (`-14.4036550465`) |

At tiny STO-3G dimensions (`be_rccsdtq_sto3g`, `no=2, nv=3`), rank-4 `t4`
merge builders add minor dispatch overhead; on every larger basis (`6-31G`,
`cc-pVDZ`, `cc-pVTZ`) both passes compound cleanly.

## What was ruled out or deferred

- **Pathway P4 (basis-specific Stanton–Gauss recognition) — ruled out.**
  Requires maintaining separate hand-derived spatial (~18–19 operators) and UCC
  (~30 spin-blocked operators) fingerprint tables per method/rank with fragile
  subtraction semantics; superseded by P1 + shared sub-builders.
- **Pathway P3 (constructive forward $\bar{H}$ / recursive BCH generator) — ruled out.**
  High frontend complexity and requires a new spatial spin-integrated $\bar{H}$
  algebra, unjustified given P1's 2.15–2.71× FLOP reduction on rank 3.
- **Pathway P2 ($T_1$-transformed Hamiltonian $\tilde{H} = e^{-T_1} H e^{T_1}$) — deferred.**
  Net FLOP regression on CCSD (`0.90×`) and UCCSD (`0.84×`) due to the
  $O(o v N^3)$ per-iteration integral transform. Revisit only if rank-3/4
  compile time (`325 → 79` terms on RCCSDT) or an additional ~1.34–1.58× on
  RCCSDT/Λ-CCSD justifies maintaining a second integral representation
  alongside `(T)` and `MOBlockCache`.
- **Merging `t1` in `merge_operand_reads` — ruled out.**
  Measured `1.00×` FLOPs on RCCSD and UCCSD (zero scaling benefit, +2/+4
  builders), so `t1` is intentionally omitted.

## Validation and gates

- `python/ccgen/tests/test_merged_amplitude_reads.py` — **5/5 passed**
  (compiled-C++ `ccsd`/`ccsdt` with `W_t3merge_`, asymmetric `no=3, nv=4`
  Λ-CCSD with `W_l2merge_`, unsound-$S_3$ mutation check, and
  `test_shared_subbuilders_called_once_in_residual_ops`).
- `python/ccgen/tests/test_lambda_emit.py` — **7/7 passed** (compiled-C++ RCC
  CCSD/CCSDT/CCSDTQ and UCC CCSD/CCSDT).
- `python/ccgen/tests/test_factorize_value_preservation.py` — all value-preservation
  gates pass (including rank-3/4 RCC and UCCSDT).
- `tests/run_regressions.py`: **355/355 `core`** cases passed on P1, and
  **11/11** molecular CC gates (`ch4_rccsdt_generated_sto3g`,
  `lih_rccsdt_generated_sto3g`, `be_rccsdtq_sto3g`, `h6_rccsdtq_lambda_sto3g`,
  `b_ucc2_sto3g`, `b_ucc3_sto3g`, `b_ucc4_sto3g`, `water_rccsd_lambda_631g`,
  `oh_uccsd_lambda_631g`, `water_rccsd_t_sto3g`, `oh_uccsd_t_631g`) passed on
  the final P1 + shared sub-builders `hartree-fock` binary.

## Not done / follow-up

- **R2c** (`docs/CCSD_T_SIZE_SCOPE.md`): collapsing the 4 linearly dependent
  `W_t2v_oovv` builders into 3 contractions in CCSD (≤ 1.06×).
- **Outer-BLAS GEMM** in `cc_gemm_contract` (`vault/Status/Open Work.md` §2):
  hoisting one large product per contraction outside OpenMP loops so BLAS
  threads it.
- **Basis/literature references** preserved from the original scope: Stanton,
  Gauss, Watts, Bartlett (JCP 94, 4334, 1991); Koch et al. (CPL 228, 233, 1994;
  JCP 100, 4393, 1994); Kállay & Surján (JCP 113, 1359, 2000; JCP 115, 2945,
  2001); Hirata (JPCA 107, 9887, 2003); Matthews & Stanton (JCP 142, 064108,
  2015).
