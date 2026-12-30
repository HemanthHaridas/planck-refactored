---
name: Open Work
description: Canonical summary of known gaps, risks, and follow-up work in planck-refactored
type: status
priority: high
include_in_claude: true
tags: [status, open-work, canonical, roadmap]
---

# Open Work

Rewritten 2026-12-27, grouped into dependency chains: work that follows from
other work sits in the same section, in the order it can close. This is the
canonical list of what remains; what is done is in
`vault/Status/Completion.md`. Each item names its scope or answer doc, which
holds the measurements and the ruled-out routes. Superseded plans are in
[the historical archive](History/Open%20Work%20investigations%20through%202026-11-06.md),
which is not a work queue. Branch state and how to run the gates are in
[the handoff](../../docs/INFRASTRUCTURE_HANDOFF.md).

Item numbers (2, 6, 7, 8, 12, 13, …) are stable because other docs cite them;
they label items inside the chains below. Priority tags rank importance for a
general-purpose program used for routine work (single points, geometries,
frequencies and interaction energies with standard spherical basis sets):
**necessary** (broken or misleading without it), **expected** (has a
workaround), **nice to have**.

**Closed items:** 1. CCSD(T), 2026-11-29. 3. Meta-GGA, 2026-12-04
(`docs/META_GGA_SCOPE.md` steps 1–4; its grid requirement is item 13). 4. The
default DFT grid, qualified for gradients, 2026-11-29
(`docs/DFT_DEFAULT_GRID_SCOPE.md`; leftovers in item 13). 4a. Default-grid
leftovers, folded into item 13. 5. CI green, 2026-11-29 (`docs/CI.md`). 9. D4
dispersion, 2026-12-04 (`docs/DISPERSION_D4.md`). 10. Range-separated RI-JK
derivatives, 2026-11-30 (`docs/RI_JK_ROUTINE.md` step 18). 11. IR and Raman
spectra, 2026-11-30 (`docs/IR_RAMAN_SPECTRA.md`). 12a. Dispersion in the
analytic KS Hessian (#263). 12b. Range-separated (erf) exchange in the
analytic RKS and UKS Hessians (#267); HSE06 pinned since libxc 7.1.2 (equal
to PySCF to 4.7e-10 Ha/Bohr²; its IR is checked externally only to ~3e-3
km/mol, PySCF's finite differences of HSE06 not converging with the step).
14. Reaction paths, 2026-12-23 (`docs/IRC_SCOPE.md`: `tsopt` (#255), the GS2
IRC with `irc` and `tsirc`; its leftovers, a rotation-invariant sign rule and
spherical fixtures, are in that doc's "Not done").

## Where to start

The order the chains can close in, following their dependency edges
(re-derived 2026-12-27). Each row points to its chain below.

| Order | Chain | Blocked by | Next step |
|---|---|---|---|
| 1 | §2 Double hybrids (item 8) | §5 step 5 (the tight grid) | DH auto-select; RI-DH done 2026-12-29 (`docs/RI_DH_GRADIENT.md`) |
| 2 | §1 ROHF, orbital-Hessian side (items 6, 12) | nothing | ~~ROHF stability~~ (#275) → ~~polarizability~~ (static, 2026-12-28) → ~~analytic Hessian~~ (2026-12-28) → ~~SOSCF~~ (2026-12-28) → ~~frozen-core ROMP2 gradient~~ (2026-12-28) → ~~dynamic α (6b)~~ (2026-12-28) → ~~ROHF Raman (6a)~~ (2026-12-28) |
| 3 | §3 CC references, B1 | nothing | done 2026-12-29 (`b1/cc-references`): `RCCReference` and `UCCReference` |
| 4 | §1 ROHF, CC side (item 6) | nothing | done 2026-12-30: ~~determinant-space ROHF-CCSD~~ → ~~general-Fock UCC~~ → ~~semicanonical prepare~~ → ~~ROHF-(T)~~ |
| 5 | §6 CASSCF gradients | step 2 waits on a decision | state-averaged gradient |
| 6 | §4 Analytic Hessians (item 12) | nothing | KS Raman, UHF Raman, RI-JK for UHF and KS |
| 7 | §5 The tight grid (item 13) | its step 1 needs ≥ 12 GB; its step 5 waits on order 1 | V5 design (startable now) |

Why this order:

- **Item 8 before item 6.** RI-DH drops the conventional N⁴ ERI tensor from
  DH geometries. The ROHF orbital-Hessian side runs in parallel. The ROHF CC
  side waits on B1, because adding the f_ov reference before the RCC/UCC
  split would mean a second rewrite.
- **CASSCF gradient steps are narrower** (excited-state geometries). The
  state-specific gradient covers ground states.
- **Raman and RI-JK for the open-shell and KS Hessians come late.** Raman
  runs are rarer than frequency runs, and the semi-numerical Hessian covers
  them correctly.
- **Item 13 sits late for its hardware, not for its importance.** Its
  workarounds are correct today, and V5's design needs no hardware. It moves
  ahead if a larger aromatic fails the ultrafine tier.

**Blocked on hardware** (run whenever the machine exists):

| Item | Needs | Chain |
|---|---|---|
| 2. SCF robustness | a machine larger than the 8 GB Mac | §9 |
| 7. Cheaper frequencies (piece D) | cluster time | §4 |
| 13, step 1 | ≥ 12 GB | §5 |
| FCIQMC walker scan | off the laptop | §13 |

**Blocked upstream:** R6, a PySCF release with a macOS arm64 wheel (→ drop
`patch_pyscf_grid_response_radii`, §12); pyscf-dispersion's macOS wheel (→
easier HF-D3 and modified-damping references, §8).

**Waiting on a decision, not on code:** a smooth wPBEh variant (§12);
`mp2_level_shift` wired in or deleted (§12); refusing `ccN` and migrating the
seven inputs (§3); the RASSCF gradient route (§6).

## 1. ROHF (items 6 and 12) — expected

Everything ROHF hangs off three roots: the ROHF orbital Hessian
(`OrbitalHessian::rohf`, done), the CC reference types (B1, §3) and the PCM
orbital-Hessian term (§7). Scope: `docs/ROHF_CORRELATION_SCOPE.md`. ROMP2
energies, analytic gradients, geomopt and frequencies are done (2026-12-24).

**On the ROHF orbital Hessian** (nothing blocks these), in order:

1. **ROHF stability** (done, #275): the internal channel from
   `OrbitalHessian::rohf`, reported on Planck's RHF scale (PySCF
   `rohf_internal` / 4), and the follow, which the HF driver now repeats
   until stable. ROHF → UHF is not a stability test.
2. **ROHF static polarizability** (done, 2026-12-28): α = ½ bᵀ A⁻¹ b on
   `OrbitalHessian::rohf`, all three fields in one GMRES solve
   (`rohf_polarizability`, `src/populations/polarizability.cpp`); gated
   against a finite field of PySCF's ROHF dipole. The dynamic α came with
   item 6b below.
3. **ROHF analytic Hessian with IR** (done, 2026-12-28,
   `docs/ROHF_ANALYTIC_HESSIAN.md`): the derivative of the ROHF gradient on
   `OrbitalHessian::rohf`, gated against finite differences of PySCF's ROHF
   gradient. Left: an ECP radical and an MPI smoke case.
4. **ROHF SOSCF** (done, 2026-12-28, `docs/SOSCF.md`): the ROHF gradient
   on `OrbitalHessian::rohf`, through the window and step solve the RHF and
   UHF loops now share. Found on the way and fixed: pure SOSCF on any HF
   reference turned linear below |g| ≈ 1e-6, from two absolute exits in the
   CIAH solve (`docs/SOSCF.md` invariant 3).
5. **Frozen-core ROMP2 gradient** (done, 2026-12-28,
   `docs/ROMP2_FROZEN_CORE_GRADIENT.md`): per-spin frozen–active blocks in the
   semicanonical basis from the full Lagrangian, singles included. Equal to FD
   of PySCF frozen-core ROMP2 energies to ≤ 8.7e-9 Ha/Bohr.
6. **ROHF Raman and the ROHF (A − B)** (`docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md`):
   - 6a. ROHF Raman, static and at a laser wavelength: **done** (2026-12-28,
     that doc's Part A). The refusal is lifted; the semi-numerical Raman
     takes the ROHF α. Gated against the PySCF route (water⁺, OH) and the
     RHF run (singlet H2O2).
   - 6b. The ROHF (A − B) and the dynamic ROHF α: **done** (2026-12-28).
     Declined and reopened the same day, after
     `docs/SPIN_ADAPTED_OPEN_SHELL_RESPONSE_SCOPE.md` Q1 (spin-pure,
     single-CSF MCSCF response) and Q2 (Hettema and Wormer, J. Chem. Phys. 93,
     3389, 1990: an outside reference, reproduced static and dynamic). Its
     Q3 (answered): the E_pq response is the whole time-dependent ROHF
     model, the second spin coupling is not a stationary direction of the
     ROHF determinant, and TD-UHF differs from it by UHF's contamination
     (0.3 % water⁺ to 30 % CN, static). No spin-adapted ROHF response is
     recommended; spin-clean excited states would be CASSCF response.

**CC side** (after B1, §3):

1. **Determinant-space ROHF-CCSD** (done, 2026-12-30,
   `docs/ROHF_CORRELATION_SCOPE.md` step 3): `solve_determinant_cc` takes
   f_ov ≠ 0 unchanged (exact H; ε only preconditions), so `uccsd` on an ROHF
   reference is a reference change. Equal to PySCF `cc.UCCSD(rohf_mf)` to
   every printed digit (OH, NH2 / STO-3G). Small systems only (16 spin
   orbitals).
2. **General-Fock UCC kernels** (done, 2026-12-30,
   `docs/ROHF_CC_GENERATED_SCOPE.md` step 1): the derived UCC emit keeps
   f_ov, which the runtime already fed, so `uccsd_gen` and `ucc2`…`ucc6`, Λ
   and the 1-RDM run on ROHF. One bundle: the f_ov terms are ≤ 0.52 % of
   the per-term cost on UHF. Equal to PySCF `cc.UCCSD(rohf)` (OH, water⁺,
   CH3 / 6-31G*), to FCI at full rank (Li `ucc3`, triplet Be `ucc4`) and to
   PySCF `make_rdm1`, every printed digit.
3. **Semicanonical ROHF in the generated prepare** (done, 2026-12-30): one
   reference in `run_uccgen`, read by every user of the CC orbitals.
4. **ROHF-CCSD(T)** (done, 2026-12-30): V gains P f_ia t_jk^bc; equal to
   PySCF UCCSD(T) on semicanonical orbitals (OH, water⁺, CH3) and to Psi4
   `ccenergy` (OH), every printed digit of E(T).

**After the PCM orbital-Hessian term (§7):** ROHF PCM, which first needs PCM
in the ROHF SCF (refused today).

**Separate designs, nice to have:** a spin-polarized inactive core in ROHF
CASSCF/RASSCF (they accept only a closed inactive core); ROHF in
full-symmetry direct SCF. ROHF-CC gradients are out of scope.

## 2. Double hybrids (item 8) — expected

Scopes: `docs/DH_GRADIENT_EXTENSIONS_SCOPE.md`, `docs/DH_IMPLEMENTATION.md`
§9. Spherical, the cc-pVDZ UKS qualification and frozen-core PT2 (RKS and
UKS, frozen virtuals too) are done (2026-12-23).

1. **RI-DH (O9): done 2026-12-29** (`docs/RI_DH_GRADIENT.md`). RI PT2 and
   the RI-JK reference, RKS and UKS, Cartesian, spherical and frozen core,
   FD-gated; with both a DH gradient has no four-centre integral. Left there:
   RI-DH under MPI, and the conventional Eq. 47 traversal (per AO quartet,
   mostly one thread).
2. **DH auto-select:** waits on the tight grid (§5 step 5), which re-qualifies
   the UKS DH gradient on it.

Also open: UKS DH gradients are qualified only on STO-3G/6-31G fixtures; O8,
response throughput (paired J/K, blocked XC action). Nice to have:
range-separated DH gradients, solvent, SCS/DOS, meta-GGA DH, DH TDDFT.

## 3. Coupled cluster and ccgen

### CC references (B1) — feeds §1

**B1: done 2026-12-29** (slice 1, orbital rotations, #249; slice 2, the CC
references, `b1/cc-references`). `RCCReference` and `UCCReference` replace
`CanonicalRHFCCReference`, each with only its family's fields; the generated-
kernel runtime is templated on the reference type, and the generator emits
the family type, so a kernel bound to the wrong family does not compile.
Every regenerated kernel equals the old one but for the type name. The ROHF
CC side (§1) is unblocked: its semicanonical reference is a third type.
Scope: `docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md`.

### CC speed, in order

The residual's own pairwise steps are 62 % / 77 % / 97 % of a CCSD / CCSDT /
CCSDTQ evaluation, so the residual items lead.

1. **CCSD(T) speed** (`docs/CCSD_T_SIZE_SCOPE.md`; water dimer / cc-pVTZ
   ~33 s): one large product per contraction outside the GEMM helper's
   OpenMP loops, so BLAS threads it (the isolated products gain 6–12×, the
   loops 1.8×).
2. **R2c:** shared builder combinations (the 4 linearly dependent
   `W_t2v_oovv` builders into 3 contractions, ≤ 1.06×).
3. **RCC quadruples are not folded by their block symmetry** (found
   2026-12-10, #206). The RCC T emit folds only the `aab` triples
   (`AAB_TRIPLES_GROUP`); UCC folds every block, quadruples included
   (`docs/CCGEN_UCC_ORBIT_FOLD.md`). Folding the two RCC CCSDTQ sectors by
   `block_symmetry_group` (order 32 for `aabb`, 36 for `aaab`) before
   factorizing, as triples are, measured statically on the production route:
   quadruples terms 11,001 → 1,331 (8.3×), residual loop volume 3.1e16 →
   6.4e15 (4.8×) at o = 10, v = 50, for a 4.2e12 symmetrizer pass. The fold
   is exact only if each sector's T residual has that symmetry, measured for
   triples (4e-15) but not for quadruples. Needed: a value gate like
   `UCCOrbitFoldTests` for the RCC quadruples sectors, and the amplitude
   symmetry kept by every RCC seed and restart path.
4. **Merging rank-4 `t2` reads.** `merge_operand_reads` covers `t2`, `v`,
   `t3`, `t4`, `l2` and `l1` (`54da0a50`), but its "Y no larger than A"
   guard (`factorize.py`, written for the rank-2 `t1·t2` case) rejects 6,115
   `t2` merges at CCSDTQ (2026-12-10 count, before `54da0a50`); the largest
   summed partner would be ~19 GiB. Replace the guard with a memory bound
   against the target residual block or the M1/M2 budgets
   (`docs/CCGEN_INTERMEDIATE_MEMORY_LOCALITY.md`), one Y built and freed per
   group, with a rewritten-vs-unrewritten value gate.
5. **R4:** re-measure against PySCF. Re-profile the production ccgen
   configuration, and measure rank 4 on its own (threaded rank 4 is slower
   on Be/STO-3G; `docs/CCGEN_GENERATED_CC_COST.md`).
6. **Λ speed:** a Λ iteration cost 2.7–3× a T iteration before shared
   sub-builders (`0f8d511a`, repeated calls in Λ-CCSD 63 of 170 → 0;
   `docs/CCGEN_DRESSING_RESEARCH_SCOPE.md`). Re-measure the ratio.
7. **Post-HF MPI** (`docs/HPC_MPI.md`, `docs/CC_MPI_SCOPE.md`): CC M0, (T)
   across ranks; CC M1, split the CCSD residual; CC M2, split memory, only
   once a node saturates. The hand-written `tensor_backend.cpp` threads only
   the dressed triples residual.

**Contraction DAG leftovers.** Shared sub-builders are built once per
`build_*_residual_ops` (`0f8d511a`). Open: no intermediate is freed after its
last reader, so peak memory is a sum of footprints, not the live set.

- **Not worth doing: recursive operator definitions.** An operator is defined
  over its subtree's leaves (`node_to_term`), so `factored_builder_steps`
  recomputes, in private scratch, a node that is itself an operator or
  another builder's scratch. Nothing is left n-ary: every residual term is
  one pairwise step (75 of 76 at CCSD, 220/221 CCSDT, 8,745/8,746 CCSDTQ; the
  last is one factor) and every builder body is factored. Measured
  2026-12-27 on the production RCC emit, every node built once in one table
  keyed by transpose-canonical shape (loop volume at o = 10, v = 50; v = 106
  saves less):

  | | Builder steps | Builder volume saved | Whole evaluation saved |
  | --- | --- | ---: | ---: |
  | CCSD | 122 → 107 | 3.1 % | 1.2 % |
  | CCSDT | 423 → 386 | 0.2 % | 0.05 % |
  | CCSDTQ | 3,077 → 2,979 | 0.2 % | ~0 |
  | Λ-CCSD | 267 → 236 | 6.9 % | 2.4 % |
  | Λ-CCSDT | 1,105 → 962 | 8.5 % | 1.4 % |

  The levers are the residual items above. #206's larger figures (CCSD
  builders 19.5 %) predate `54da0a50` and `0f8d511a`. Not measured: choosing
  the contraction trees jointly across terms for more sharing, rather than
  one term at a time.

### CC methods and densities

- **Λ-CC → the CC gradient** (`docs/CC_LAMBDA_SCOPE.md`), in order: an
  end-to-end density gate at rank ≥ 3, against a numpy reference or against
  FCI where CCSDTQ is exact; the CC 2-RDM, kernels and gates first, storage
  once the CC gradient needs it (`docs/CC_TWO_RDM_SCOPE.md`). Independent:
  ESP and charges from the CC density (unrelaxed; the ESP code accepts any AO
  density).
- **κ-response engine** (`docs/KAPPA_RESPONSE_ENGINE_SCOPE.md`): ccgen
  deriving the orbital response and emitting it onto AO kernels. Not
  started. K0, an algebraic oracle for `OrbitalHessian`, stands alone. K3
  onward pays off only once orbital-relaxed MP2/CC gradients consume it.
- **Higher (T)-type corrections** (`docs/CCSDT_Q_SCOPE.md`): CCSD[T],
  CCSDT(Q), CCSDTQ(P) and their Λ variants. The non-Λ projections already
  generate; their gates need a CFOUR or MRCC value.
- **CC model names** (`docs/CC_APPROXIMATE_MODELS_SCOPE.md`). `ccN` means
  rank N, so `cc3` runs full CCSDT. Left: migrate seven inputs and refuse
  `ccN` (your decision). CC2, CC3 and CCn proper wait for an excited-state CC
  scope.
- **Generated RCCSDT** (`docs/CCGEN_GENERATED_CC_COST.md`): re-run the
  hand-written timings in the ladder (the generated solver now takes more
  iterations); its residual plateaus near 1.7e-10; decide whether `ccsdt`
  routes to a dressed build by default. The four
  `{h2,lih,water,ch4}_rccsdt_sto3g` cases fail on routing, a known defect.
- `TensorOptimized` RCCSDT (nice to have).

### ccgen housekeeping

- **Retire `PLANCK_CC_INCLUDE_INTERMEDIATES`.** Mandatory spin adaptation
  (B6) makes it inert: CMake passes `--include-intermediates` and the
  generator drops it silently. `apply_cse` has no caller outside tests.
  Refuse the option at configure time, as B6 did for the other retired
  modes, and delete the dead CSE code.
- **UCC** (`docs/CCGEN_UNRESTRICTED_CC.md`, `docs/CCGEN_UCC_ORBIT_FOLD.md`):
  `wick`-engine coverage and a durable amplitude-antisymmetry gate; a
  dressed-vs-undressed UCC timing; the order-576 symmetrize pass on a larger
  system; spin-resolved `tensor_symmetries` entries.
- **Hand-written tensor-solver DIIS is fragile.** Review the small Be rank-4
  reference offset before changing its pin.
- **Factorizer:** a canonical tie-break, so results don't depend on term
  order (`docs/CCGEN_RED_TESTS.md`).
- **Parallel generation differs from serial.** `_wickaccel` is not
  spawn-safe, and the raw merge is partition-local. Serial is correct;
  `test_parallel_generation_matches_serial` is marked `expectedFailure`.
- **The dressed spin-adapted route is retired.** If one of its seven
  `expectedFailure` tests passes unexpectedly, the composition was fixed
  (`docs/CCGEN_DRESSING_AND_SPIN_ADAPTATION.md`).

## 4. Analytic Hessians and frequencies (items 12 and 7) — expected

The UHF (#257), ROHF, RKS (#260) and UKS (#261) Hessians run under `hessian auto`
with IR, for LDA, GGA, global and range-separated hybrids, with D3/D4, on the
default grid or finer. Every element equals PySCF. Everything else takes the
semi-numerical Hessian, which is the workaround. Answer:
`docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md`. Left, most-used first:

- **ROHF:** done (§1 step 3). ROHF Raman runs on the semi-numerical Hessian (§1 6a); the analytic one is Part 2 of `docs/OPEN_SHELL_ANALYTIC_RAMAN_SCOPE.md`.
- **KS Raman:** ∂α/∂x needs the third functional derivative of E_xc and the
  nuclear derivative of f_xc.
- **UHF Raman, then ROHF Raman, analytic** (scope:
  `docs/OPEN_SHELL_ANALYTIC_RAMAN_SCOPE.md`): one derivative of the response
  Lagrangian for per-spin or tied generators, in full-F̃ (no ε) form; gated by
  the semi-numerical UHF and ROHF Raman cases. Speed only.
- **RI-JK for UHF and KS**. The fitted ERI Hessian twin is
  RHF only.
- **Meta-GGAs:** τ's second derivative, on `grid ultrafine` as their
  gradients are; on any other grid only after §5.
- **Gates not in the suite:** an ECP radical. KS
  under MPI is gated by `water_rks_pbe_analytic_hessian_mpi_smoke` and
  `h2o_cation_uks_pbe_analytic_hessian_mpi_smoke` (on `irc/gs2`).
- **The KS speedup over the semi-numerical Hessian is not measured.** Since
  2026-12-24 the XC terms run per AO block and the RKS f_xc as one threaded
  batch: ethanol B3LYP / spherical 6-31G* takes 28 s and 2.2 GB at four
  threads (it swapped at 10.6 GB before).

**7. Cheaper frequencies: only the cluster measurements are left**
(`docs/FREQUENCY_CLOSURE_SCOPE.md` piece D, blocked on cluster time):
semi-numerical and analytic MPI scaling on one and two nodes, a 30–40-atom C1
molecule run both ways, and the analytic path's memory. Runbook:
`tests/benchmarks/CLUSTER_RUNBOOK.md`.

## 5. The tight DFT grid (item 13, with 4a) — expected

A τ-aware pruning rule ("V5") and the tight preset. Scopes:
`docs/META_GGA_SCOPE.md` step 5 and `docs/DFT_DEFAULT_GRID_SCOPE.md`. One
item, because the same large-aromatic qualification data (anthracene) decides
both. The workarounds today:

- Meta-GGA gradients, geomopt and frequencies run only on `grid ultrafine`
  (`validate_qualified_meta_gga_grid`), about 2× the default. The default
  grid failed the orientation audit (benzene M06-L 4.9e-5 Ha/Bohr against the
  3e-5 tier). `@ultrafine` passes with only 3× margin (benzene M06-L
  9.8e-6), so larger aromatics may need V5 for correctness, not just cost.
- The tight preset (`pyscf-nwchem-2.13@ultrafine`) has no user-facing name.

In order:

1. Run anthracene and the other large-aromatic fixtures on a ≥ 12 GB machine.
   Both decisions need that reference-grid data. V5's design (step 2) can
   start before it.
2. Design V5 and qualify it under `docs/DFT_GRID_CONVERGENCE.md`: XC energy,
   D:V_XC and D:f_XC:D against a large reference grid, with a blind holdout.
   Fixtures: Minnesota functionals, open shells and aromatics (the cases that
   failed), alongside the GGA fixtures.
3. Rerun the gradient orientation audit (`tests/dft_grid_orientation_audit.py`)
   against the `docs/DFT_DEFAULT_GRID_SCOPE.md` tiers.
4. Choose the tight grid: V5 if it passes at lower cost, otherwise name
   `pyscf-nwchem-2.13@ultrafine`. Relax `validate_qualified_meta_gga_grid`
   for it and re-pin the meta-GGA gradient gates.
5. Re-qualify the UKS DH gradient on that grid (re-run the FD on
   `ch3_radical_uks_b2plyp_v4_gradient_spherical_ccpvdz`), then DH
   auto-select (§2).
6. Then: meta-GGA analytic Hessians on that grid (§4).

**Other meta-GGA leftovers** (`docs/META_GGA_SCOPE.md`):
- VV10 in the response kernels (TDDFT, SOSCF, stability, polarizability,
  Raman) needs the VV10 second derivative. Those workflows refuse VV10 by
  name today.
- Laplacian-dependent functionals (BR89, TB09) stay refused until one is
  wanted.
- PCM and D3 with a meta-GGA run, but no case covers them.

## 6. CASSCF

**Gradients** (`docs/CASSCF_GRADIENTS_SCOPE.md`): the state-specific gradient,
optimizations and frequencies are merged (#250, #251). In order:

1. State-averaged: the CI-relaxed SA Hessian in the shared GMRES; PySCF
   `sacasscf` gates.
2. RASSCF: **decide** whether to optimize the RAS1/2/3 rotations or add their
   response.
3. RI-CASSCF.

**Optimizer and robustness:**
- **Any CASSCF optimizer change** must rerun the PySCF gates and both SA-2
  SAD policies (`water_casscf_sa2_sto3g_sad_guess{,_uphill}`, tagged
  `extended`: run them with `--suite all --case <id>`). It must keep the
  plateau exit (`sa_g ≤ max(1e-6, tol_mcscf_grad)`).
- **An unreproduced OpenMP hang** (once, 2026-10-28, `water_cas44_631g`,
  libgomp on macOS). If it recurs, capture `sample <pid>`.
- **Transcript labels** should name the selected candidate uniquely
  (cosmetic). Keep the SA-2 single-pair escape probes.
- **Performance** (`docs/CASSCF_PERFORMANCE.md`): stopped at 1.3× behind
  PySCF on water cc-pVTZ C2v, which was accepted. Resume only with a new
  target.

## 7. Solvation and the response operators

**The PCM term of the orbital Hessian** (`docs/CAPABILITIES.md`) is the root.
It enters the singlet channels only. After it, each of these can close:
PCM stability analysis, PCM SOSCF (which falls back to DIIS under PCM today),
the PCM polarizability, PCM TDDFT, PCM Raman, and ROHF PCM (§1).

Independent PCM leftovers (`docs/PCM_GEOMETRY.md`): imaginary-mode following
under PCM, tolerance-linked pair screening, a cheaper φ_el contraction.
Counterpoise under PCM is in §10.

## 8. Spectroscopy, TDDFT and dispersion

- **Correlated IR** (MP2, double hybrids) needs their relaxed dipole.
- **Resonance Raman** needs damped (complex-ω) response.
- Analytic Raman outside RHF is §4 (KS, UHF) and §1 (ROHF); PCM Raman is §7.
  The semi-numerical route covers UHF and KS Raman today.
- **Rydberg states and diffuse bases** (`docs/RYDBERG_ORBITALS_SCOPE.md`). No
  regression case uses a diffuse basis. In order: matrix-free TDDFT, reusing
  the KS stability (A + B) operators, then diffuse-basis cases. The wall is
  dense TDDFT: range-separated functionals need two nb⁴ tensors, so benzene
  aug-cc-pVDZ needs 28 GB.
- **D3 follow-ups** (`docs/DISPERSION_D3.md`, nice to have): HF-D3 and
  modified damping. Their references need a hand-built shared simple-dftd3
  until pyscf-dispersion loads on macOS arm64 (§12).

## 9. SCF robustness (item 2) — necessary

32-water RKS hits `max_cycles`. It runs and iterates, at 4.8 GB. Scope:
`docs/SCF_CONVERGENCE_MEDIUM_SYSTEMS_SCOPE.md`. In order: reproduce it on the
current build (needs a machine larger than the 8 GB Mac), then SAD, SOSCF
stall, level shift, then EDIIS+DIIS, depending on what the reproduction
shows.

## 10. BSSE, workflows and other capability gaps — nice to have

- **Counterpoise:** N-body counterpoise, counterpoise gradients and geomopt,
  counterpoise under PCM (refused today), further post-HF ghost-atom checks.
- **Imaginary-mode following** in `planck-dft` (refused by name) and under
  PCM (§7).
- The incremental KS J/K build.
- Conventional symmetry-unique ERI storage.

## 11. Build, infrastructure and tests

**Infrastructure/design remediation**
([scope](../../docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md)). A1, A2 and A3 are
complete; B1 (§3) and B2 have their first slices merged. Open:

- **B2** ([answer](../../docs/CAPABILITIES.md)): slices 1 and 2 merged (#249,
  #253); slice 3 (2026-12-28) moved the spherical, RI-MP2 and RI-JK checks of
  `hartree-fock` into `METHOD_SUPPORT`, with no change in what is accepted
  (99,840 combinations compared). Left: whether `mp2_use_ri` should keep
  refusing a Hartree-Fock ROHF gradient.
- **After A3:** the `WorkingState` grouping (A2 2c, about 300 references),
  immutable configuration, and merging the RKS/UKS SCF loops with shared HF
  convergence (which also takes in the per-loop final-check bodies). Each
  needs its own scope and numerical gates.
- **B8:** structured results ([answer](../../docs/RESULTS_SCHEMA.md)).
  Slice 1 (2026-12-28) added the schema version, identity, status and failure
  record, and the null policy for non-finite numbers. Slice 2 (2026-12-29)
  added the FCIQMC estimators with their error bars, the TDDFT roots and
  the CC dipole, and moved the CASSCF natural occupations and root energies
  into `Calculator::Results`. Left: the migration of `checks` to
  `json_checks`, case by case. Done: the energies (381 pins, 2026-12-29),
  and the gradients, frequencies/IR/Raman and counterpoise (533 checks,
  2026-12-30), and `point_group` in the head with its 31 checks
  (2026-12-30), and the derived gradient max/rms and polarizability
  invariants with their 126 checks, and the TDDFT roots (69 checks; all
  2026-12-30). Left (`docs/RESULTS_SCHEMA.md`, "What remains"): unmapped
  correlated energies, IRC and saddle values, the CC dipole, and checks that
  need new `json_checks` forms; the stability eigenvalues and convergence
  diagnostics stay on the log (decided).
- **B5:** exercise a real fork PR (needs a second GitHub account) and any
  macOS or alternate-compiler runs. **B7:** runtime provisioning.
- **A4 follow-up:** public tensor fields and raw-pointer view lifetimes still
  require caller discipline.
- **Recording the frame in the density provenance** (A2 stage 4), once a
  caller reuses a density across a reorientation; none does today.

Also:
- **Doc renames.** 18 answers are still named `_SCOPE`, `_HANDOFF` or
  `_PLAN`, with 228 references. `build/cp-1/resume/rename_docs.py` does the
  rename; a rehearsal passed. Build and smoke after applying it.
- **libxc 7.2.2 or 7.3: revisit when PySCF moves**
  (`docs/LIBXC_MIGRATION_SCOPE.md` step 2). Planck runs 7.1.2 with PySCF;
  7.2.2 was measured on 2026-12-24 and moves no value past 1.5e-10 Eh and no
  runtime past noise, so the pin stays.
- **Callgraph Profiling** (`.github/workflows/callgraph.yml`) is still
  disabled.

**Verification gaps:**
- **A published head-to-head benchmark against PySCF**
  (`docs/PYSCF_BENCHMARK_SCOPE.md`). Not started. Baker's 30-molecule
  optimization set (energies, optimization steps, frequencies) and S66
  (energies, SCF iterations, time per iteration, memory), both codes on the
  same machine under one condition table.
- **Full symmetry:** D∞h, C∞v and Kh do not use the full-group ERI
  reduction. The spherical full-symmetry test ladder should grow beyond
  NH3/CH4.
- **Thread-count identity on Linux at nb ≥ 65.** Every nb³ product (Cᵀ M C)
  called from serial code is threaded by the OpenMP OpenBLAS at
  `OMP_NUM_THREADS` (it ignores `OPENBLAS_NUM_THREADS`), whose threaded and
  serial drivers can round differently on x86 (R11). No gate covers a system
  that large. Decide between serial BLAS outside Planck's loops (cost:
  threaded BLAS for large products) and a gate that accepts it.
- **The log gate does not compare `.uvvis.dat` files,** only the peak table
  built from the same spectrum.
- **Records to reconcile, not redo blindly:** the Auto-table refit
  (`45ef3cef`) and the Boys v1.2.1 re-pin checklist.

## 12. Correctness decisions and external dependencies

- **HSE06 energy finite differences are unreliable by construction.**
  libxc's wPBEh `s_scaling_2` jumps by 5.15e-4 at s = 1. The analytic
  gradient is right (≤ 1.2e-10 against PySCF). Henderson et al. (2009) eq. 9
  is the smooth replacement (libxc's unused `s_scaling_3`; Gaussian's
  `HSEH1PBE`). Open decision: is a smooth variant ever needed? Docs:
  `docs/WPBEH_S_SCALING_SCOPE.md`, `docs/WPBEH_SMOOTH_RESEARCH_SCOPE.md`.
- **PySCF's DFT gradient is wrong on ECP and ghost atoms.** It sets Bragg
  radii by Z − n_core. Fixed upstream in v2.15.1 (pyscf/pyscf#3598), which
  has no macOS arm64 wheel (pyscf/pyscf#3659) and whose sdist does not build
  (#3656). Next (R6): at the next release, compare the unpatched references
  against the 2.15.0-patched ones, then drop `patch_pyscf_grid_response_radii`
  and pin the version (`docs/PYSCF_ECP_GRID_RESPONSE_SCOPE.md`).
- **pyscf-dispersion has no working macOS wheel on PyPI since 1.0.0.** Its
  universal2 wheel carries an x86_64-only library. The fix is
  pyscf/dispersion#14 (deployment target, gfortran pinned to GCC 15, the
  arm64 job on `macos-15`), open for issue #11. Its fork run built the arm64
  1.7.0 wheel, which the analytic D3 Hessian gate uses; how to fetch and
  install it is in `tests/pyscf/d3_hessian_references.py`. Once #14 is
  released, the D3 references (`d3_references.py`) can drop the hand-built
  library and move to it.
- **`mp2_level_shift` is parsed but applied nowhere.** The only code that
  reads it is the double-hybrid gradient guard, which refuses a non-zero
  value. Either wire it into the MP2 denominators or delete the keyword.

## 13. Performance (non-CC)

None of these blocks correctness. Take each up only with a current profile.
CC and ccgen speed is §3; CASSCF is §6.

- **DFT:**
  - AO screening stage 2, what is left after the dense consumers were
    ported (`docs/DFT_DENSE_AO_RETIREMENT.md`): spatial point sorting, shell
    prescreening (`docs/DFT_DEFAULT_GRID_SCOPE.md`), and running the DH
    XC-II blocks on their kept AOs (speed, not memory).
  - A joint J+K pass. J and K are ~41 % of a naphthalene B3LYP gradient run.
- **SCF and ERI kernels** (`docs/ERI_KERNEL_VS_LIBCINT.md`,
  `docs/ERI_SHELL_QUARTET_FOCK_BUILD.md`, `docs/SCF_VS_PYSCF.md`): rerun the
  Planck-vs-PySCF tables; route the conventional Auto hoist through Rys2D;
  G0, R1b, C5 and F3, each behind its stated threshold; the redundant
  primitives in the `-RIFIT` files.
- **Shell-pair granularity** (`docs/SHELLPAIR_GRANULARITY_HANDOFF.md`), in
  order: B-4, Phase C, derivative block fallbacks, then Phase E last.
- **RI-JK and BLAS** (`docs/ERI_FOCK_BLAS_SCOPE.md`): the unpacked `B_Q` is
  rebuilt every Fock build (~8 %). B3, LAPACK `dsyevd` for large
  diagonalizations with an n ≈ 200 cutoff, waits until a run at nb ≳ 1000
  shows diagonalization in the phase timer.
- **RI** (`docs/RI_KERNEL_PERFORMANCE.md`): RI-K exploiting B_Q sparsity on
  extended systems (its own scope), and the deferred 3c screening (K2). The
  RI-JK Fock build runs one fitted J/K per channel, with no shared pass. RI
  under MPI, step M2 (`docs/RI_MPI_SCOPE.md`).
- **Gradients** (`docs/GRADIENT_INTEGRAL_PERFORMANCE.md`): block density
  screening, and a stored-ERI UMP2 response.
- **FCI F2:** `occupied_orbitals` still returns a vector (~0.1–0.2 %).
- **FCIQMC** (`docs/FCIQMC_SCALING_INVESTIGATION.md`). The Cr₂ CAS(12,18)
  projections still sit above the variational bound, by 0.165–0.231 Eh.
  - Next: the walker scan (25k/100k/400k) on exact CAS(12,13), −2064.746875
    Eh, off the laptop
    (`tests/inputs/exploratory/fciqmc/cr2_cas12_13_walkers_*.hfinp`).
  - Side questions: a −4 mEh mean offset on CAS(12,10), and a shift error
    bar 2–6× the seed spread.
  - The opt-in probabilistic spawning no longer has any effect and can be
    removed.

## 14. Maintenance

- **Reports compute what they print:** `log_esp_report_dft` and both
  `log_multipole_report`s, though a report should compute nothing (left by
  A3).
- A shared `SpatialQuartetLayout` for the OS, HGP and Rys scratch,
  bitwise-gated across all three engines.
- Deduplicate the full-group AO-transform code (`group_operations.cpp`,
  `mo_symmetry.cpp`).
- Audit reversed-shell-pair reconstruction in the explicit-engine and
  screened gradient fallbacks.
