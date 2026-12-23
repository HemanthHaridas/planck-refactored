# What does Planck need to find a transition state and follow its reaction path (IRC)?

Answer, 2026-12-23. Step 1, the transition-state search, landed in #255; step 2,
the IRC, on `irc/gs2`. Status lives in `vault/Status/Open Work.md` (item 14,
closed). The teaching derivation, with the HCN ⇌ HNC profile figure, is in §20 of
`docs/PLANCK_TEACHING_GUIDE.md`.

## Short answer

Two modules and three `calculation` values, in both binaries:

- `tsopt`: P-RFO with Bofill updates from an exact starting Hessian, then a
  frequency run through the saddle check (step 1).
- `irc`: the Gonzalez–Schlegel (GS2) path in mass-weighted Cartesians from the
  input geometry, which must pass the saddle check.
- `tsirc`: `tsopt`, then the IRC from its result, reusing the TS frequency run's
  Hessian, so the path needs no second Hessian.

Everything else already existed in a form both binaries call: the gradient at a
geometry (`Opt::run_scf_gradient`, `planck-dft`'s gradient runner), the Hessian
with its vibrational analysis (`Freq::compute_hessian` or the analytic Hessians
under `hessian auto`), and the endpoint optimizers.

## What was built

| Piece | Where |
|---|---|
| `CalculationType::Irc`, `TsIrc`; `uses_saddle()` for the shared rules | `src/base/types.h` |
| `irc_step` (0.1 amu^½·Bohr), `irc_max_points` (50), `irc_direction` (`both`, `forward`, `backward`) in `%begin_geom` | `OptionsGeometry`, `src/io/io.cpp` |
| The saddle check and sign rule | `Opt::saddle_mode` (`src/opt/irc.cpp`) |
| GS2, the endpoint minima, the report and the results | `Opt::run_irc` (`src/opt/irc.cpp`) |
| Mass-weighted translation/rotation projection | `Opt::internal_displacement_basis(xyz, masses)` |
| One copy-out of a frequency run to `Calculator::Results` | `Freq::store_hessian_result` (replaced one copy per driver) |
| The path in the results JSON: `irc`, `irc_endpoints` | `src/io/results_json.h`, `Results::IrcPoint` |
| Refusals: constraints and PCM, as for `tsopt` | `src/scf/capabilities.cpp` |

**The saddle check** returns the normalized imaginary mass-weighted mode when
the vibrational analysis has exactly one imaginary frequency, or a predicate
("has 2 imaginary frequencies, not 1: …") for the caller to name its subject.
`tsopt` runs it on its result, `irc` on its start. **The sign rule:** forward
is the direction in which the mode's largest-magnitude component is positive
(the lower index wins a tie), and the log names that component. It is fixed per
input frame, not under rotation. From the same HCN TS in geomeTRIC's
orientation forward goes to HNC; from Planck's own `tsirc` run it goes to HCN.

**GS2.** Per point:
1. A pivot half a step down the path: along the imaginary mode for the first
   point, along −g after it.
2. The energy minimized on the hypersphere of radius s/2 about the pivot, on a
   quadratic model. y(λ) = (H − λ)⁻¹(Hp − g) with λ below H's lowest
   eigenvalue; |y(λ)| is monotonic there, so bisection finds the one root. The
   hard case puts the remaining length along the lowest eigenvector.
3. The model Hessian starts from the TS Hessian (mass-weighted) and takes a
   Bofill update after every gradient, across points too.
4. The point is converged when the gradient is parallel to the radius,
   |sin θ| ≤ 1e-3. That takes 2–3 gradients per point on the fixtures.

A direction stops when max|g| < `geomopt_grad_tol`, when the energy rises, when
the path **turns back** (the new point lies within half a radius of the last:
near a minimum the lowest point on the sphere is the last point itself), or
after `irc_max_points`. Its last point is then minimized by the optimizer that
`opt_coords` selects, as an optimization's is. The run ends back at the TS,
with its energy, gradient and frequencies published, plus the path and the
minima.

**Report:** each point's s, E, E − E_TS, max|g|, gradient count and sin θ, and
its geometry at 8 decimals. Then a path table in path order (backward
reversed, the TS, forward) and each direction's minimum. The JSON `irc` array
holds direction, point, signed arc length, energy, max|g| and coordinates;
`irc_endpoints` holds the minima.

## Gates

References: `tests/pyscf/irc_references.py`, PySCF 2.15 + geomeTRIC 1.1. It
finds the TS with `transition=True` (or takes the input's), runs geomeTRIC's
IRC (`irc=True`), and minimizes each end at GAU_TIGHT. E(s) is compared at
Planck's arc lengths, with s computed the same way from both programs'
geometries: consecutive frames are Kabsch-aligned and the mass-weighted chords
summed. Before the comparison was sound, three things about geomeTRIC had to
be found:

- **Its IRC needs the bond topology.** Its default coordinates (`tric`) read
  `M.molecules`, which only a bond-order engine builds. With PySCF's engine it
  raised `AttributeError`. The script builds the topology first and runs in
  Cartesians.
- **It returns one trajectory, minimum → TS → minimum.** The first version
  assumed it started at the TS, and the "differences" were 6e-2 Eh. The script
  splits at the TS frame.
- **Its forward is not Planck's.** Directions are matched by the minimum each
  one reaches.

Its step is `trust` (Å) × |L√m|, L the Cartesian-normalized imaginary mode. The
script sets `trust` so that the step equals Planck's `irc_step`.

| Case | TS | Minima vs geomeTRIC | E(s) vs geomeTRIC |
|---|---|---|---|
| `hcn_hnc_tsirc_631gd` (RHF/6-31G\*) | −92.7919534188 Eh, equal | HCN 3e-11, HNC 1.4e-9 Eh; RMSD ≤ 8e-5 Å | 3.0e-5 Eh |
| `hcn_hnc_irc_631gd` (from geomeTRIC's TS) | equal | the same two minima, directions swapped (the frame) | — |
| `vinyl_alcohol_13shift_tsirc_321g` (RHF, C1) | −151.9131025378 Eh | 4.0e-9 and 3.9e-9 Eh; RMSD 1.2e-4, 4.9e-4 Å | 6.8e-5 / 5.5e-4 Eh (3.2e-5 / 1.1e-4 at half geomeTRIC's step) |
| `vinyl_alcohol_13shift_b3lyp_tsirc_321g` (`planck-dft`, analytic RKS TS Hessian) | 4.4e-9 Eh above geomeTRIC's −152.8643043130 | Planck 4.0e-8 and 1.2e-8 Eh *lower*; RMSD 1.4e-4, 9.5e-5 Å | 6.2e-5 / 1.6e-4 Eh |

- **The E(s) differences are geomeTRIC's step error, not Planck's.** Halving
  Planck's step on HCN changes E(s) by at most 2.8e-6 Eh and the path lengths
  by 4e-4. Halving geomeTRIC's moves its E(s) toward Planck's (3.0e-5 → 1.2e-5)
  and its path lengths from 3.25 and 4.32 to 3.225 and 4.30, against Planck's
  3.20 and 4.29. The C1 RHF case behaves the same way: at half geomeTRIC's
  step its differences fall from 6.8e-5 and 5.5e-4 to 3.2e-5 and 1.1e-4 Eh,
  and its path lengths approach Planck's. The pins are therefore the endpoints
  and the TS (1e-8 Eh), not E(s).
- **B3LYP is pinned at 1e-7.** Planck's minima are lower than geomeTRIC's on
  the same grid, by 4.0e-8 and 1.2e-8 Eh: geomeTRIC's GAU_TIGHT stops short on
  the flat torsions, as the TS search's 4e-9 already showed.
- **The RMSD gate of 1e-4 Å is too tight for floppy minima.** The vinyl alcohol
  minima agree with geomeTRIC's to 4e-9 Eh, but their OH and CH3 torsions are
  nearly flat at `geomopt_grad_tol 1.5e-5`, so the geometries differ by
  1.2e-4 and 4.9e-4 Å. The energy is the gate there.
- **Refusals,** checked before the SCF or by the saddle check:
  `water_irc_minimum_rejected` (0 imaginary modes),
  `vinyl_alcohol_irc_two_modes_rejected` (2), `water_irc_constraints_rejected`,
  `water_irc_pcm_rejected`.
- **Under MPI:** `hcn_hnc_tsirc_631gd_mpi_smoke` compares every row of the path
  table (s and E) and both minima with serial at 2 ranks.
- **Internal checks, in the log of every point:** sin θ ≤ 1e-3. The energy
  falls monotonically (a rise ends the direction). The first point lies along
  the imaginary mode by construction.

**Fixed on the way.** The first HCN run repeated its last point (the minimum on
the sphere was the previous point) and then failed in the endpoint
minimization. The fixed-IC optimizer's line search breaks at the linear HCN
minimum, where redundant internals have a singular bend. The turn-back stop
and the `opt_coords` choice (Cartesian L-BFGS by default) fixed both.

## Cost

One Hessian at the TS: the TS frequency run's under `tsirc`, analytic for
RHF/UHF/RKS/UKS under `hessian auto`, otherwise semi-numerical. Then 2–3
gradients per point and the two endpoint minimizations. HCN `tsirc`: 12 s
(about 80 points); vinyl alcohol RHF `tsirc`: 11 s; vinyl alcohol B3LYP: 4–9
minutes on the 8 GB Mac, depending on load (`extended`). Peak memory is that of
one gradient.

## Not done

- Spherical-basis fixtures. The path code never touches the basis: it calls
  the gradient runners, which handle both.
- Path methods with a Hessian at every point (LQA, Hessian-based
  predictor-corrector), and chain-of-states methods (NEB, string).
- Reaction-path Hamiltonians, projected frequencies along the path and
  variational TST rates.
- IRC on excited states (no TDDFT gradient), state-averaged CASSCF (no
  gradient yet), counterpoise (no gradient), constrained IRC, PCM.
- A rotation-invariant sign rule (for example, along a named internal
  coordinate). It waits for a case that needs "forward" to mean the same thing
  across differently oriented inputs.
