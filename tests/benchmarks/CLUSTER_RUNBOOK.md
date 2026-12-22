# Running cluster benchmarks (`scale_bench.py` and Open Work item 7D)

What to run, in what order, and what to bring back.

This runbook covers two cluster measurement tracks:

1. **SCF scaling and memory (`scale_bench.py`, Q1–Q4):** strong scaling past
   one node's cores (Q1), confirming the post-#151 DFT memory wall stays closed
   (Q2), where replicated diagonalization starts to bite (Q3), and the
   real system-size ceiling (Q4).
2. **Frequency / Hessian scaling (Open Work item 7D, §5 below):** semi-numerical
   vs analytic MPI scaling on 1–2 nodes, a 30–40-atom C1 molecule run both ways,
   and analytic-Hessian peak memory (`docs/FREQUENCY_CLOSURE_SCOPE.md` §D).

---

## 0. Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=ON
cmake --build build -j
```

`-DBUILD_MPI=ON` is **required** for the MPI arm — without it there is no
`build/planck-mpi` and Q1/Q3 silently report `NO DATA` (the fixture skips rather
than fails). Confirm all three binaries exist:

```bash
ls build/hartree-fock build/planck-dft build/planck-mpi
```

### Launcher

The fixture calls `mpirun -n <k>` by default. If your site uses something else:

```bash
export MPIRUN="srun"              # SLURM
export MPIRUN_EXTRA="--oversubscribe"   # Open MPI only, if ranks > cores
```

`--oversubscribe` is **not** passed by default — it is an Open-MPI-only flag and
Intel MPI / MPICH / srun reject it as an unknown option, killing every rank.

---

## 1. Correctness gate first (cheap — do not skip)

```bash
tests/benchmarks/scale_bench.py --verify-only --build-dir build
```

Expect every rank count to print `dE = 0.00e+00` and the gate to `PASS`.

**Why this and not the timings first:** MPI bugs are *logic* bugs, not scale
bugs. A wrong reduction gives plausible-but-wrong numbers, not a crash. If this
fails, every timing below is measuring a code that computes the wrong answer,
and the whole allocation is wasted. This costs a couple of minutes on the
smallest system.

The fixture enforces this itself: it **refuses to report a single timing** if the
gate fails.

---

## 2. The real run

```bash
tests/benchmarks/scale_bench.py \
    --build-dir build \
    --sizes 8,12,16,24,32 \
    --ranks 1,2,4,8,16,32 \
    --basis 6-31g \
    --methods hf,dft \
    --threads 1 \
    --out scale.json
```

Notes on the knobs:

- **`--threads 1`.** Keep it there for the scaling sweep. Mixing OpenMP and MPI
  scaling confounds both — you cannot tell a rank-scaling problem from a
  thread-scaling one. Run a separate `--threads N --ranks 1` sweep afterwards if
  you want the OpenMP curve.
- **`--sizes`** are water-chain lengths in *molecules* (3 atoms each). With
  6-31g cartesian, `nb = 13 x nwater`, so `8,12,16,24,32` gives
  `nb = 104,156,208,312,416`. The HPC scope asked for a 30–50 atom fixture;
  `--sizes 16` is 48 atoms.
- **`--ranks`** should reach at least 16 to say anything about strong scaling.
  Two ranks proves distribution works; it does not prove it *scales*.
- **Neither HF nor DFT should OOM on `nb^4`.** Post-#151, DFT's J and K
  (including range-separated short-range K) use the same memory-direct,
  MPI-distributed path as HF, and #156 added MPI grid rank-splitting. If DFT
  dies where HF survives, treat that as a regression, not an expected ceiling.

A SLURM wrapper, if useful:

```bash
#!/bin/bash
#SBATCH --nodes=1 --ntasks=32 --cpus-per-task=1 --time=04:00:00
module load openmpi            # or your site's MPI
export OMP_NUM_THREADS=1
tests/benchmarks/scale_bench.py --build-dir build \
    --sizes 8,12,16,24,32 --ranks 1,2,4,8,16,32 \
    --basis 6-31g --methods hf,dft --out scale.json
```

---

## 3. Memory (Q2) — verifying the post-#151 DFT memory wall stays closed

```bash
tests/benchmarks/scale_bench.py --memory-only --basis 6-31g --out memory.json
```

This is 1 rank, `max_cycles=1` (peak RSS is set by the first iteration — no point
converging an SCF to measure a memory high-water mark), and a size ladder
(`8,12,16` waters by default; override with `--sizes` on a cluster) where the
old `nb^4` tensor would have hurt.

**Historical pre-#151 baseline (laptop, before memory-direct DFT J/K):**

| nb | `nb^4` tensor | HF (fused) | DFT (pre-#151) | ratio |
|---|---|---|---|---|
| 52 | 58 MB | **9 MB** | 169 MB | 19x |
| 104 | 936 MB | **12 MB** | 1198 MB | **98x** |

**Post-#151 expected behavior:** Neither HF nor DFT allocates the `nb^4` tensor
(`docs/HPC_MPI.md`). In `--memory-only`, the `nb^4_MB` column is a pre-#151
**counterfactual**, not a target to track. DFT still carries genuine `O(nb^2)`
grid + AO-on-grid buffers that HF lacks, so the raw DFT/HF ratio is not 1x;
instead, `scale_bench.py` fits the DFT peak-RSS exponent against `nb`:

- **exponent ~ `nb^2` (≤ 3.0)** — memory wall is closed (grid + AO-on-grid buffers).
- **exponent > 3.0 (`nb^4`) or DFT OOM where HF survives** — regression in the
  memory-direct J/K path (`_compute_2e_j_direct` / `_compute_2e_k_uhf_direct`).

---

## 4. What to report (Q1–Q4)

Bring back **`scale.json`** and **`memory.json`**. Everything below is derivable
from them, but the four headline numbers are what matter:

### Q1 — does the MPI Fock/grid build strong-scale?

Both HF (fused loop + linear-index bra-stripe) and DFT (distributed J/K from
#151 + grid rank-split from #156) are distributed. `scale_bench.py` evaluates
strong scaling for **both** methods using the Karp–Flatt serial fraction
`f = (1/S - 1/n) / (1 - 1/n)` rather than a raw efficiency threshold (a fixed
4% serial cost gives 45% efficiency at 32 ranks by Amdahl's law alone, which is
healthy, not an imbalance):

- **`max(f) < 0.08`** (flat or falling with `nb`) — healthy Amdahl fixed cost
  (replicated diag + 1e). Tier 1 holds for both HF and DFT.
- **`max(f) > 0.15`** (or `f` rising monotonically with rank count) — genuine
  load imbalance or communication overhead to investigate.

### Q2 — did the post-#151 DFT memory wall stay closed?

Report: **the fitted DFT RSS exponent vs `nb`**, the worst DFT/HF RSS ratio,
and whether both HF and DFT survived the largest tested `nb` (`docs/HPC_MPI.md`).
An exponent > 3.0 or a DFT OOM where HF survives is a bug.

### Q3 — where does replicated diagonalization bite?

Report: the **non-scaling fraction for both HF and DFT** at the largest `nb`,
at max ranks (alongside the Karp–Flatt `f` values from Q1).

Diagonalization is `O(nb^3)` and is **not** distributed — every rank does all of
it. Because both HF and DFT SCF Fock/grid builds are distributed (#151 + #156),
the non-scaling residue is `diag + 1e + Allreduce` for both methods. To
attribute the residue by phase, run `phase_bench.py`.

- **< 30%** — replicated diag holds. ScaLAPACK stays deferred.
- **> 30%** — distributed diag is the next tier, not a someday item.

### Q4 — the regression fixture to commit

Report: **the largest system that runs in under ~60 s/iteration serially.**

That becomes the first scale-proving case in `tests/regression_cases.json`. The
regression suite now includes medium molecules up to benzene (12 atoms), but it
still lacks the 30–50 atom scale-proving fixture the HPC scope asked for.

---

## 5. Open Work item 7D — frequency / Hessian scaling and memory

`vault/Status/Open Work.md` (item 7D) and `docs/FREQUENCY_CLOSURE_SCOPE.md` §D
require four cluster measurements to close item 7 ("cheaper frequencies"):

1. **Semi-numerical MPI speedup (`hessian numerical`):**
   - Run `planck-mpi` at **1, 2, 4, 8, and 16 ranks** on **1 node and 2 nodes**
     (`OMP_NUM_THREADS=1` per rank, matching the clean scaling discipline above).
   - Covers the fallback frequency path used by UHF, KS (RKS/UKS), PCM, and
     correlated methods (`docs/FREQUENCY_COST.md`).
2. **Analytic RHF Hessian MPI scaling (`hessian analytic` / `hessian auto`):**
   - Run the same rank counts (**1, 2, 4, 8, 16 ranks**, 1 and 2 nodes) on RHF
     frequencies (exact and, optionally, `scf_ri_jk`).
   - Only the integral passes split across ranks; 1e terms, ECP terms, and
     dense algebra are replicated, so this sweep locates the analytic MPI
     ceiling.
3. **30–40-atom C1 molecule, both methods, one node:**
   - Run a 30–40-atom C1 geometry (no point-group reduction) with both
     `hessian numerical` and `hessian analytic` on one node.
   - Confirms the speedup trend behind making `hessian auto` default to
     analytic (measured at 6.7× on 18-atom C1 cyclohexane / 6-31G).
4. **Analytic Hessian peak memory (`O(N · nb²)`):**
   - Measure per-rank peak RSS (using GNU `/usr/bin/time -v` as in
     `scale_bench.py`) on the 30–40-atom C1 molecule, both without and with
     `raman .true.`.
   - The analytic path holds `3N` matrices each of `S^x`, `F^x`, and derivative
     integrals, plus (with Raman) `3 × 3U` known densities and `9N`
     dipole-derivative matrices. If this binds on the 30–40-atom run, the
     remediation is processing response columns in blocks (at the cost of one
     extra integral pass per block; CPHF already solves in blocks).

Report for item 7D: wall time and per-rank peak RSS tables across rank counts
and node counts for both `hessian numerical` and `hessian analytic`, plus the
analytic/semi-numerical speedup and memory verdict on the 30–40-atom C1 case.

---

## 6. Expected surprises

- **A 1.00x DFT speedup at 2 ranks (or ~50% efficiency) is a BUG, not expected
  behavior.** Pre-#151, DFT did not distribute J/K and showed 1.00x at 2 ranks;
  post-#151 (distributed J/K) and #156 (grid rank-split), DFT must scale with
  ranks just like HF. If DFT shows 1.00x at 2 ranks, stop and investigate a
  regression in the MPI path.
- **Small systems report `too small to judge`.** Below ~50 ms per iteration the
  efficiency number is measuring process startup, not scaling. Deliberate.
- **Every run exits non-zero under `--memory-only`.** `max_cycles=1` means the
  SCF is *intentionally* not converged. Peak RSS is still valid — it is set on
  the first iteration. The fixture does not treat this as a failure (an earlier
  version did, and reported a false ceiling on every row).
