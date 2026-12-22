# What does Planck need to find a transition state and follow its reaction path (IRC)?

Scope, opened 2026-12-21. Nothing here is built. It expires when the steps land:
rewrite it then as the answer to its question. Status lives in
`vault/Status/Open Work.md` (item 14).

## Short answer

Two modules (a TS optimizer and the path) and three `calculation` values.
Almost everything they consume already exists in a form both binaries call:

- the energy and gradient at a geometry (`Opt::run_scf_gradient` and
  `planck-dft`'s gradient runner);
- the Hessian at the transition state, with its mass-weighted modes
  (`Freq::compute_hessian`, or the analytic RHF Hessian under `hessian auto`);
- an optimizer for the endpoints (`Opt::run_geomopt_ic`).

What is new: a transition-state optimizer (step 1) and the Gonzalez–Schlegel
path that starts from its result (step 2). TS optimization comes first. The
IRC consumes its output, its Bofill update and its saddle check, and a TS is
useful by itself for barrier heights. Done the other way round, every IRC
would start from a geometry found outside Planck.

## What exists

| Piece | Where | What IRC uses it for |
|---|---|---|
| Energy + gradient at a geometry, basis/PCM rebuilt, warm start | `Opt::run_scf_gradient` (`src/opt/geomopt.h`); `GradientRunner` for `planck-dft` | every point on the path |
| Hessian, frequencies, `mass_weighted_modes`, `n_imaginary` | `Freq::compute_hessian` (`src/freq/hessian.h`); analytic RHF under `hessian auto` | the TS check and the first step |
| Displacement along an imaginary mode | `follow_imaginary_mode` (`src/hf_driver.cpp`) | a model only: it steps along the **mass-unweighted** mode a fixed Cartesian length. IRC steps in mass-weighted coordinates |
| IC-BFGS and L-BFGS minimizers | `src/opt/geomopt.cpp` | minimizing each endpoint |
| One per-geometry state transition | `SCF::move_to_geometry` | stops one geometry's caches leaking into the next |
| Method support table | `METHOD_SUPPORT` (`src/scf/capabilities.cpp`), `FUNCTIONAL_SUPPORT` (`src/dft/capabilities.cpp`) | `tsopt`, `irc` and `tsirc` rows: allowed wherever an analytic gradient is |

Not there: any saddle-point search, a Bofill (or any non-positive-definite)
Hessian update, and a sign convention for the normal modes.
`vibrational_analysis` returns eigenvectors with arbitrary phase, so
"forward" is not reproducible yet.

## Steps

### 0. Input, support and the saddle check

- `calculation tsopt`, `irc` and `tsirc` in both binaries (new
  `CalculationType` values). Support is that of `calculation gradient` for
  the method: one row per table, no new rule. Refuse constraints, ghost atoms
  and counterpoise.
- **One saddle check, shared by both steps.** Given a Hessian, it returns the
  imaginary mass-weighted mode, or refuses with the count unless
  `n_imaginary == 1`. `tsopt` runs it on its result, `irc` on its start.
- **Sign rule:** forward is the imaginary mass-weighted mode with its
  largest-magnitude component positive (on a tie, the lower index wins). It
  is stated in the log, so "forward" means the same thing in every run.

### 1. Transition-state optimization

`calculation tsopt`: partitioned rational-function optimization (P-RFO,
Baker 1986). It maximizes along one Hessian eigenvector and minimizes along
the rest.

- **Hessian:** exact at the first step (analytic RHF under `hessian auto`,
  semi-numerical otherwise), then Bofill updates (a Murtagh–Sargent/Powell
  mix). BFGS cannot be used, because it keeps the Hessian positive definite
  and so erases the negative eigenvalue being followed. The update goes in
  `src/opt/`, where step 2 reuses it.
- **Coordinates:** Cartesians, with translations and rotations projected out
  (`internal_displacement_basis`). The exact Hessian is Cartesian. Moving it
  into the redundant internal coordinates would need the second-derivative
  term K = Σ g_q ∂²q/∂x², which `intcoords` does not compute, and an
  iterative back-transform for every step.
- **Mode:** the lowest at the start. After that, the mode with the largest
  overlap with the previous step's, not the lowest. An input keyword to
  climb a different starting mode waits for a case that needs it.
- **Trust radius** with the usual ratio test. Converge on the
  `geomopt_grad_tol` gradient criterion and the displacement criterion.
- **End:** a frequency run at the result, through the saddle check. The
  frequencies are reported as in `calculation frequency`.
- Symmetry: as in an optimization, the SCFs along the path run without the
  point group (`move_to_geometry` drops it), and the final symmetry SCF
  detects it again before the frequency run. A symmetric start stays
  symmetric, because the force along every non-totally-symmetric mode is
  zero and P-RFO leaves a mode with zero force alone.

### 2. The IRC (Gonzalez–Schlegel, GS2)

`Opt::run_irc(calc, gradient_runner, hessian_runner)` in `src/opt/irc.{h,cpp}`,
called by both drivers. `calculation irc` starts from the input geometry,
which must pass the saddle check. `calculation tsirc` runs step 1 and starts
from its result, reusing step 1's final Hessian, so one Hessian serves both.

`%begin_geom` keywords:
- `irc_step`: arc length per point in mass-weighted Cartesians, amu^½·Bohr,
  default 0.1;
- `irc_max_points`: per direction, default 50;
- `irc_direction`: `both` (default), `forward` or `backward`.

Symmetry is off. A non-totally-symmetric mode breaks the point group on the
first step, as in CASSCF following.

- **Coordinates:** mass-weighted Cartesians, x = M^½ R, with translations and
  rotations projected out of every step. The IRC is the steepest-descent path
  in this metric, so it is coordinate-independent in the small-step limit.
  Internal coordinates (geomeTRIC's choice) only change the discrete points.
- **First point:** x₁ = x_TS ± s·v, where v is the normalized imaginary
  mass-weighted mode. The TS gradient is zero, so the first step cannot use
  the gradient.
- **Every later point (GS2, 1989/1990):** pivot x* = x_k − (s/2)·g_k/|g_k|.
  Then minimize the energy on the hypersphere |x − x*| = s/2. At convergence
  the gradient is parallel to x − x*. The constrained minimization takes a few
  gradients per point and uses a quadratic model with a Lagrange multiplier.
  The model Hessian starts from the TS Hessian and is updated with step 1's
  Bofill update, because the curvature along the path turns from negative
  to positive.
- **Stop** when the gradient's largest component falls below
  `geomopt_grad_tol`, when the energy rises between points, or after
  `irc_max_points`. Then minimize from the last point with the existing
  IC-BFGS, so each direction ends on a real minimum.
- **Report** (shared formatting, both binaries): a table of direction,
  point, arc length s (computed from the geometries, not by counting steps),
  E, E − E_TS and the largest gradient component; each point's geometry; the
  endpoint minima. The results JSON gets an `irc` array (direction, s,
  energy, coordinates) plus both endpoints.

## Gates

References: `tests/pyscf/irc_references.py`, PySCF 2.15 with Planck's basis
files and geomeTRIC 1.1 (`transition=True` for the TS, `irc=True` for the
path), both already in `tests/pyscf/.venv`. Confirm first that PySCF's
`geometric_solver` passes `irc` through and what geomeTRIC's step length
means in its own units. The comparison below uses only geometries and
energies, so neither answer changes the gates.

- **Saddle check (step 0).** At geomeTRIC's TS, Planck's imaginary frequency
  matches PySCF's Hessian to ≤ 1 cm⁻¹. A start with 0 or 2 imaginary modes is
  refused.
- **TS optimization (step 1).** From a displaced start, Planck reaches
  geomeTRIC's TS to 1e-8 Eh and 1e-4 Å RMSD, with the imaginary frequency
  within 1 cm⁻¹. One start that minimizes under BFGS shows that Bofill keeps
  the negative eigenvalue. One symmetric TS (the HCN ⇌ HNC TS is planar)
  keeps its point group.
- **IRC endpoints (step 2).** Each direction's minimized endpoint equals PySCF +
  geomeTRIC's minimum to 1e-8 Eh and 1e-4 Å RMSD.
- **The path.** E(s) agrees with geomeTRIC's profile at common arc lengths,
  with arc length computed the same way from both sets of geometries. Agree
  the tolerance from Planck's own step convergence: run at s and s/2 to
  measure the discretization error, then pin at that level. Point-by-point
  equality is not a valid gate, because the two codes' coordinates give
  different discrete points.
- **Internal checks, no reference needed:**
  - the first step lies along the imaginary mass-weighted mode;
  - at every converged point the gradient is parallel to x − x* (|sin θ| ≤ 1e-3);
  - E decreases monotonically in each direction;
  - forward and backward meet smoothly at the TS (matching |dE/ds|).
- **`tsirc`** gives the same path as `irc` started from `tsopt`'s geometry,
  with one Hessian computed instead of two.
- **Fixtures:**
  - HCN ⇌ HNC, RHF/6-31G\*, Cartesian then spherical;
  - one C1 reaction (vinyl alcohol ⇌ acetaldehyde 1,3-H shift, RHF/3-21G),
    because a planar or symmetric path hides terms;
  - the same C1 reaction with B3LYP in `planck-dft`;
  - one `*_mpi_smoke` case;
  - `*_rejected` cases for 0 and 2 imaginary modes, constraints and
    counterpoise.

## Cost

One Hessian at the TS: analytic for RHF, otherwise 6N gradients, or fewer
with symmetry, which is off here. Then a few gradients per point. A
50-point, two-direction path is a few hundred gradients, so it costs about as
much as a modest optimization plus one frequency run. Peak memory is that of
one gradient.

## Not in this scope

- Path methods with a Hessian at every point (LQA, Hessian-based
  predictor-corrector), and chain-of-states methods (NEB, string).
- Reaction-path Hamiltonians, projected frequencies along the path and
  variational TST rates.
- IRC on excited states (no TDDFT gradient), state-averaged CASSCF (no
  gradient yet), counterpoise (no gradient).
- Constrained IRC.
