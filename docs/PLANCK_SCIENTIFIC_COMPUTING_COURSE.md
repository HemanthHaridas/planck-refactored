# Scientific Computing and Software Engineering with Planck

A 14-week course note for BTech and MSc students, built around the Planck quantum chemistry program.

**Course format:** one 90-minute lecture and one 2-hour laboratory each week, with approximately 2–3 hours of independent work. Students use Planck to perform experiments, read the implementation, and develop small, reviewable improvements. Basic Python is assumed; the required C++, numerical analysis, and electronic structure ideas are introduced in the course.

**Relationship to the teaching guide:** the [Planck Teaching Guide](PLANCK_TEACHING_GUIDE.md) explains the scientific methods from theory to code. This companion explains how to develop, test, maintain, and evaluate scientific software using those methods. Read the two together: this course supplies the engineering questions, while the teaching guide supplies deeper algorithmic derivations.

**Source basis:** updated against the local checkout at revision `f32c573bc` (31 December 2026), including current documentation and schema updates. Paths and named functions below refer to that checkout. Historical comments and documentation are evidence to investigate, not substitutes for inspecting executable code. Proposed classroom extensions are explicitly identified; they are not claims that Planck already provides those features.

## 1. Why use Planck to teach scientific computing?

Scientific computing connects a model of nature to a numerical approximation and then to an executable program. A calculation can fail at any of these boundaries. Correct C++ cannot repair an inappropriate physical model. A sound equation can produce an incorrect answer if tensor indices are permuted. A correct kernel can become unreliable when the surrounding workflow reuses an old checkpoint or interprets a gradient in the wrong units.

Planck makes these connections concrete. Its inputs describe molecules and methods; its C++ implementation constructs integrals and solves numerical problems; its Python wrapper supports experiments; its tests compare algorithms, enforce contracts, and exercise failures. A small water calculation gives students a tractable entry point into a substantial research code.

The central course question is:

> What evidence would justify trusting this result, and what software design makes that evidence inexpensive to obtain again?

A student should leave able to explain the answer for one calculation and one code change. Merely reproducing an energy printed in a handout is insufficient.

### 1.1 Learning outcomes

By the end of the course, students should be able to:

- Trace a result from input parsing through numerical kernels to structured output.
- State a function's scientific assumptions, units, shapes, invariants, and failure behavior.
- Distinguish model error, discretization error, iterative error, floating-point error, and implementation defects.
- Design tests using small analytic examples, independent implementations, invariances, and end-to-end regressions.
- Diagnose a failure using a minimal reproducer, controlled experiments, and intermediate quantities.
- Maintain an acyclic module dependency graph and enforce architectural boundaries with executable checks.
- Make a small source change with tests, documentation, and a readable review description.
- Measure performance while controlling accuracy, workload, initialization, and execution environment.
- Explain the limits of a validation claim and produce an experiment another student can reproduce.

### 1.2 What students need before starting

Students need Python functions, loops, lists, dictionaries, files, and basic NumPy; matrix multiplication, eigenvalues, derivatives, and norms; and elementary command-line navigation. They do not need prior coupled-cluster theory or experience writing large C++ programs.

Provide a short preparatory exercise covering a NumPy matrix product, reading JSON, running a shell command, and making a Git commit. Use the results to assign support, rather than to exclude students. BTech students can emphasize interfaces, builds, and performance; MSc students can emphasize numerical assumptions and scientific validation. Both groups must complete the common core.

### 1.3 The minimum scientific vocabulary

An atomic orbital (AO) is a basis function used to represent an electron's spatial behavior. A molecular orbital (MO) is a linear combination of AOs. A density matrix summarizes occupied orbitals. Hartree–Fock (HF) approximates the many-electron problem with a self-consistent one-electron problem. Restricted HF (RHF) uses paired electrons in common spatial orbitals; unrestricted HF (UHF) allows different alpha and beta spin orbitals.

A basis such as STO-3G is a finite approximation space. Self-consistent field (SCF) iteration seeks a density consistent with the operator it generates. Density functional theory (DFT) changes the energy model and introduces, in Planck, numerical grid evaluation of exchange-correlation terms. A gradient is the derivative of energy with respect to nuclear coordinates; force is its negative.

Keep RHF and small molecules as the common running example. Introduce DFT, density fitting, and generated coupled-cluster code only when they illuminate an engineering principle. The course does not require students to implement a production electronic structure method from scratch.

## 2. Course organization and assessment

### 2.1 Semester map

| Week | Scientific computing question | Engineering focus | Laboratory evidence |
|---|---|---|---|
| 1 | What exactly produced this number? | Reproducible execution and provenance | First calculation and run record |
| 2 | Where does a result come from? | Architecture and data ownership | Source trace and contract map |
| 3 | How should an experiment be automated? | Python APIs, errors, and structured data | Serial batch runner and failure ledger |
| 4 | When does linear algebra become unreliable? | Conditioning and numerical contracts | Orthogonalization experiment |
| 5 | Has an iterative solver actually converged? | State, residuals, and stopping rules | SCF convergence study |
| 6 | How do we test without an exact answer? | Oracles, invariants, and regression design | Layered test proposal and implementation |
| 7 | Is the derivative correct? | Units, frames, and finite differences | Gradient validation report |
| 8 | How do we isolate a defect? | Debugging and evidence-based diagnosis | Minimal reproducer and regression |
| 9 | How do we change code safely? | C++, ownership, interfaces, and refactoring | Small reviewed patch |
| 10 | How do we maintain an acyclic architecture? | Dependency DAGs, CMake, and CI | DAG audit, boundary fixture, and test inventory |
| 11 | What actually limits performance? | Complexity, memory, profiling, and benchmarking | Accuracy-controlled benchmark |
| 12 | What changes when work runs in parallel? | Reductions, races, and reproducibility | Thread-scaling study |
| 13 | Can generated scientific code be trusted? | Intermediate representations and independent checks | Generator pipeline audit |
| 14 | Can someone else defend and reproduce the work? | Review, release evidence, and scientific communication | Capstone demonstration and handoff |

### 2.2 Teaching rhythm

Use the lecture for a 10-minute prediction, 30 minutes of concepts, a 25-minute source walkthrough, a 15-minute worked example, and a 10-minute exit question. In the laboratory, spend 15 minutes establishing a baseline, 65 minutes investigating, 25 minutes comparing evidence, and 15 minutes recording conclusions. Pair students and rotate the person operating the computer and the person reviewing assumptions.

Do not begin each class with an unbounded tour of the repository. Give students two or three named functions to inspect and a question those functions can answer. An initial source trace should fit on one page.

### 2.3 Assessment

| Component | Weight | What earns credit |
|---|---|---|
| Laboratory portfolio | 35% | Reproducible inputs, appropriate comparisons, interpretation, and limitations |
| Individual debugging exercise | 15% | A justified diagnosis and a test that detects the defect |
| Mid-course practical | 15% | Trace an unfamiliar result and design a credible validation plan |
| Capstone project | 25% | A small useful change or investigation with independent evidence |
| Individual explanation and peer review | 10% | Explain assumptions, critique evidence, and respond to review |

Do not grade the last decimal place without specifying the method, geometry, numerical settings, and tolerance. A well-diagnosed failed calculation is more valuable than an unexplained successful run. Group submissions should include an individual explanation so that every student demonstrates understanding.

## 3. Instructor preparation and classroom environment

### 3.1 Freeze a teaching baseline

Choose a revision before the semester and record it in the course repository. Preserve the input fixtures, source, compiler configuration, and expected test selection together. Avoid silently moving students to a newer branch halfway through an assignment. A deliberate baseline update should explain what changed and which results must be regenerated.

Provide a prepared build for the first classes. The [Quickstart](../QUICKSTART.md) and [main README](../README.md) give platform-specific dependencies. The current project uses C++23 and CMake; a first configure can fetch external dependencies. The first class should teach experiments, not spend its entire time downloading and compiling dependencies.

Planck's scientific executables require an issued runtime license. Arrange authorized classroom access before assigning molecular calculations. For a build-tree executable, the documented runtime location is `build/runtime/license.json`. Do not put license contents in student submissions. If access is unavailable, use the explicitly unlicensed checks and instructor-supplied archived outputs; label analysis of those outputs as such, rather than claiming a fresh molecular run. See [license behavior](LICENSE_GATE.md) and [CI coverage](CI.md).

A typical build command, after the platform dependencies and runtime access have been arranged, is:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --target hartree-fock planck-dft --parallel 4
```

The compiler flags on macOS may need the explicit choices documented in the Quickstart. For classroom variants, use separate build directories such as `build-course-serial` and `build-course-openmp`. Compiler and dependency settings belong to the build record.

### 3.2 Keep experiments separate from fixtures

Run all commands in this note from the repository root unless stated otherwise. Put copied inputs and outputs under a student experiment directory. Planck may write checkpoint and other sidecar files near inputs. Do not repeatedly run a shared tracked fixture in place and then distribute its altered directory as a clean baseline.

```bash
mkdir -p course-work/week01
cp tests/inputs/regression/hf/water_rhf_energy_engine_compare.hfinp course-work/week01/water.hfinp
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./build/hartree-fock course-work/week01/water.hfinp --json course-work/week01/water.json > course-work/week01/water.log 2>&1
```

Check the exit status immediately after the run with `echo $?`; zero indicates successful process completion. Then inspect the log and JSON. A process exit status alone does not establish scientific adequacy.

Record the revision and local changes:

```bash
git rev-parse HEAD
git status --short
```

Use different filenames for different geometries and parameter settings. For fresh-start comparisons use the same initial-guess policy, such as `guess hcore`, and do not introduce checkpoint restart in just one variant.

### 3.3 A run record is part of the result

Each laboratory record should contain the scientific question, complete input, input checksum, source revision and patch if dirty, executable location, build type, compiler, relevant dependencies, platform, thread settings, command, exit status, log, structured result, and analysis script. Record seeds for stochastic experiments, while recognizing that a seed alone does not guarantee parallel bitwise reproducibility.

Separate observations from interpretation. “The two total energies differ by this amount” is an observation. “The implementations agree within the stated error budget on this case” is a bounded conclusion. “The implementations are correct” needs much broader evidence.

## 4. Week 1 — A calculation as a reproducible experiment

### Concepts and source reading

Begin with the copied water fixture from Section 3. Read its `%begin_control`, `%begin_scf`, `%begin_geom`, and `%begin_coords` blocks. The fixture selects RHF, STO-3G, Cartesian functions, the OS integral engine, an H-core initial guess, and no symmetry. It explicitly sets `max_cycles`, `tol_energy`, and `tol_density`.

Explain the five distinct choices in a result: physical model, approximation space, numerical algorithm, implementation, and environment. Changing STO-3G to a larger basis is a scientific approximation change. Changing an integral engine should preserve the intended integral values within numerical tolerance. Changing thread count changes execution, not the intended model.

Read [the executable entry point](../src/driver.cpp) and [the JSON serializer](../src/io/results_json.h). Ask students to locate the command-line path from input file to result output rather than infer it from filenames alone.

### Laboratory

Run the baseline, repeat it with the same settings, and compare the JSON scalars. Then change only the basis to `6-31g` in a copied input. Record the changed energy, elapsed time, and basis dimension reported in the log. Keep the geometry and RHF model fixed.

Students write a short run manifest and identify every uncontrolled variable they initially forgot. They must distinguish total energy from electronic energy and nuclear repulsion. For this plain RHF calculation without dispersion or correlation, electronic energy plus nuclear repulsion should reconstruct the total to serialization and rounding accuracy.

### Expected observations and assessment

The larger basis generally changes the energy and increases computational work. For nested variational spaces and comparable converged states, an enlarged HF space cannot raise the minimum variational energy; an arbitrary change of basis or solution branch is not automatically that experiment. Do not supply a universal water reference energy: geometry matters.

**Submission:** two inputs, two structured results, logs, and a one-page explanation of what was held fixed. **Exit question:** if two students obtain different energies, what information should they compare before changing code?

## 5. Week 2 — Architecture, data flow, and scientific contracts

### Concepts and source reading

Trace this concrete path using [input parsing](../src/io/io.cpp), [core types](../src/base/types.h), [the HF driver](../src/hf_driver.cpp), and [SCF implementation](../src/scf/scf.cpp):

```text
.hfinp input
  -> parsed options and molecular geometry
  -> coordinate preparation and basis construction
  -> overlap, kinetic, nuclear-attraction, and electron-repulsion integrals
  -> SCF iteration
  -> optional downstream methods and properties
  -> structured results and human-readable diagnostics
```

`Calculator` carries options, molecular and basis data, numerical state, and results. This makes cross-stage information readily available, but creates a useful design discussion about coupling: a function that accepts the entire object may depend on more state than its signature reveals.

In `Molecule`, input and working coordinates have different roles. The guide documents `coordinates` and `standard` in Angstrom, and `_coordinates` and `_standard` in Bohr. The JSON writer exports `_standard` as `coordinates_bohr`. Units and frames are therefore part of the interface, even when the language type is just a matrix.

### Worked contract

For `SCF::build_orthogonalizer(S, threshold)`, write the contract before reading its implementation: a real symmetric overlap matrix with eigenvalues above a chosen floor is expected; success returns a matrix X satisfying approximately X-transpose S X = I; failure returns a diagnostic rather than a valid-looking matrix. The implementation uses `std::expected` and rejects a near-singular overlap matrix instead of silently deleting basis directions.

A full contract includes dimensions, units, domain restrictions, ownership, effects on shared state, and failure behavior. “Takes a matrix and returns a matrix” is not enough.

### Laboratory and assessment

Follow `tol_energy` from an input keyword through its option field to the convergence check. Separately follow geometry from input to `coordinates_bohr`. Produce a small dependency diagram and two contract cards. Identify one dependency on mutable state and one place where a more explicit interface could help.

**Expected observation:** directory organization alone does not reveal every dependency; inspect function calls and ownership. **Submission:** source links, a data-flow diagram, and contract cards. **Exit question:** how could a units error pass all shape checks?

## 6. Week 3 — Python workflows and reliable interfaces

### Concepts and source reading

Read [python/planck.py](../python/planck.py) alongside [results_json.h](../src/io/results_json.h). `planck.run` launches a binary with `--json`, captures its diagnostic output, parses the JSON via `load_results` (which validates `schema_version == 1` and rejects non-JSON `NaN`/`Infinity` constants), and raises `RuntimeError` if `proc.returncode != 0` or `status != "ok"`, surfacing the structured `FailureRecord` from `results_json.h`. On success, it adds `log` and `returncode` and supplies `None` for certain absent optional properties.

The JSON contract is distinct from the human log. In the inspected serializer, `scf_total_energy` describes the SCF total and `total_energy` uses the current total, which may include correlation. `electronic_energy` excludes nuclear repulsion and dispersion but includes the PCM solvation contribution. Adding `solvation_energy` to it again would double-count that term. Read [energy-term semantics](RESULTS_JSON_ENERGY_TERMS.md) before writing generic energy-accounting assertions.

The current payload exposes SCF convergence status as `scf_converged`, but does not expose every diagnostic a workflow might want (for example, there is no iteration-count field, and no key literally named `converged`). Identify the actual schema first; an explicitly documented diagnostic field can be a later student extension.

### Worked Python example

Run this from the repository root after Week 1:

```python
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path("python").resolve()))
import planck

result = planck.run(
    Path("course-work/week01/water.hfinp").resolve(),
    binary=Path("build/hartree-fock").resolve(),
    timeout=120,
)
energy = result["total_energy"]
if not isinstance(energy, (int, float)) or not math.isfinite(energy):
    raise ValueError("Expected a finite total energy")
print(f"E = {energy:.12f} Eh")
print("Gradient available:", result["gradient"] is not None)
```

The `python/pyproject.toml` package is for `ccgen`; do not assume installing that package also installs a general `planck` Python distribution. The explicit local import above makes the classroom dependency visible.

### Laboratory and assessment

Build a serial batch script around `run`, with a separate input path for each case. Save a record for success or failure, including input identity and exception type. Test a successful calculation, a missing input, a nonexistent executable, and a bounded timeout using a controlled test process. A failed case must remain distinguishable from an energy of zero.

Inspect automatic executable selection: the current wrapper searches input text for `%begin_dft`. Discuss comments, case handling, and the benefit of an explicit binary in controlled experiments. These are interface design questions, not permission to silently alter the parser.

**Expected observation:** robust automation requires failure semantics as well as successful parsing. **Submission:** batch script, results, and failure examples. **Extension:** investigate `run_many` in Week 12; do not rely on it for the first serial exercise.

## 7. Week 4 — Numerical linear algebra and conditioning

### The mathematics behind a contract

In a nonorthogonal AO basis, the orbital problem is

\[
FC = SC\varepsilon.
\]

For a positive-definite overlap matrix with eigendecomposition S = U s U-transpose, symmetric orthogonalization forms

\[
X = U s^{-1/2} U^T, \qquad X^T S X = I.
\]

The transformed problem uses F-prime = X-transpose F X. Small eigenvalues of S amplify errors through the inverse square root. A tiny residual from the eigensolver does not make an ill-conditioned physical representation well-conditioned.

Read `build_orthogonalizer` and `initial_density` in [scf.cpp](../src/scf/scf.cpp). Relate each matrix expression to the equations. Discuss the deliberate failure path for near-singular S. A pseudoinverse or truncated subspace would be a different algorithm with additional choices and tests.

### Laboratory

First use a small pedagogical NumPy model, independent of the integral engine:

```python
import numpy as np

for delta in (1e-2, 1e-6, 1e-10, 1e-14):
    S = np.array([[1.0, 1.0 - delta], [1.0 - delta, 1.0]])
    values, U = np.linalg.eigh(S)
    X = (U * values**-0.5) @ U.T
    defect = np.linalg.norm(X.T @ S @ X - np.eye(2))
    print(delta, values.min(), np.linalg.cond(S), defect)
```

This intentionally explores difficult matrices without implementing Planck's threshold guard. Add that guard as a second version and compare the meaning of “returned an answer” with “satisfied a stated numerical contract.” Then identify how the corresponding C++ routine reports failure.

Use a dimensionless orthogonality residual and a justified tolerance; do not choose a tolerance just because it accepts today's output. Discuss how matrix size, scale, and conditioning affect a useful threshold.

### Expected observations and assessment

As delta decreases, the condition number grows and numerical error can increase. Exact behavior depends on floating-point arithmetic and the linear algebra library. The smallest delta need not give a smoothly increasing measured residual.

**Submission:** a table or plot, derivation of the two eigenvalues, and a proposed boundary test. **Exit question:** why does testing only S = I tell us little about numerical robustness?

## 8. Week 5 — Iterative methods, state, and convergence

### Concepts and source reading

SCF repeatedly constructs an operator from a density and solves for a new density. A schematic closed-shell iteration is:

```text
P_old -> F(P_old) -> solve generalized eigenproblem -> P_new
      -> evaluate energy and convergence metrics
      -> accept, accelerate, or continue
```

For a spin-summed closed-shell density, P = 2 C-occupied C-occupied-transpose. An occupation convention changes factors in the Fock and energy expressions; students must write that convention next to the formula.

Read `restricted_iteration_metrics`, `unrestricted_iteration_metrics`, and `is_converged` in [scf.cpp](../src/scf/scf.cpp). The inspected stopping rule checks energy change, RMS and maximum density changes, and a DIIS residual guard. The DIIS criterion has a floor because residual arithmetic has a different noise behavior from subtracting successive densities. A stationary SCF solution still need not be the global minimum or stable against every orbital perturbation.

DIIS combines previous iterates using residual information. Read [the coefficient solver](../src/base/diis_coefficients.h) and [its conditioning tests](../tests/diis_conditioning.cpp). Near-dependent residuals produce an ill-conditioned small solve: acceleration has its own numerical problem inside the larger numerical problem.

### Laboratory

Copy the water input into variants with `tol_energy` and `tol_density` set to matched sequences such as 1e-6, 1e-8, and 1e-10. Keep `guess hcore`, engine, basis, and thread count fixed. Compare energy differences relative to the tightest successful run, iteration counts from the log, and runtime. Do not label the tightest run an exact physical reference.

Compare `use_diis .true.` and `.false.` on one instructor-qualified case. Set `max_cycles 1` in a separate copy to examine nonconvergence behavior. Record the process status and wrapper exception rather than allowing an incomplete result into a dataset.

### Expected observations and assessment

Tighter thresholds may require more iterations but do not guarantee a visibly different final energy. DIIS may help substantially, while difficult cases can stall or reach a different branch. Successive tiny changes can indicate stagnation; a residual asks whether the defining equation is actually satisfied.

**Submission:** convergence table and an explanation of why energy change alone is insufficient. **MSc extension:** explain cancellation in total-density changes for unrestricted calculations and why spin-resolved residual information matters. **Exit question:** should a test require exactly the same iteration count on every platform?

## 9. Week 6 — Testing when exact answers are scarce

### A hierarchy of evidence

Verification asks whether the implementation solves the intended mathematical problem. Validation asks whether the model and approximations are adequate for the scientific purpose. Agreement with another implementation is useful verification evidence, but shared approximations or shared defects can survive that comparison.

| Test level | Example in Planck | What it can reveal | What it cannot establish alone |
|---|---|---|---|
| Algebraic or local | DIIS coefficients remain finite and sum to one | Defective small linear solve | Correct molecular energies |
| Independent kernel oracle | Fused accumulation versus explicit tensor contraction | Indexing and multiplicity errors | Correct integral values if both consume the same bad integrals |
| Metamorphic or invariance | Energy under translation or atom permutation | Coordinate and assembly defects | Correct absolute energy |
| Differential | Integral engines or external reference program | Disagreement between implementations | Which implementation is right without further evidence |
| End-to-end regression | Input, executable, expected metric, tolerance | Broken user-visible workflow | Coverage of untested methods or molecules |
| Structural contract | Evaluated CMake dependency graph | Forbidden coupling or wrong test registration | Numerical correctness |

Read [fock_accumulate.cpp](../tests/fock_accumulate.cpp), [the regression manifest](../tests/regression_cases.json), and [the runner](../tests/run_regressions.py). The accumulation tests compare symmetry-aware operations with explicit contractions, including repeated-index cases. Some file-header comments describe earlier development stages; identify current calls before concluding that an implementation is unused.

### Tolerances are scientific decisions

A common comparison uses

\[
|a-b| \leq \mathrm{atol} + \mathrm{rtol}|b|.
\]

For a near-zero quantity, absolute tolerance dominates. For total energies, a permissive relative tolerance can hide a scientifically significant absolute difference. A gradient tolerance carries energy-per-length units. Every submission must name the quantity, units, norm, reference, and reason for its tolerance.

Reject non-finite values explicitly. A comparison involving NaN can otherwise behave unexpectedly. Do not update reference numbers merely because a code change produced different numbers.

### Laboratory and assessment

Use `python3 tests/run_regressions.py --list` to inspect available cases (note `--list` prints all cases with their `[tags]` without filtering by `--suite`). Select a small `[smoke]` case appropriate to the classroom build, then run it with `--suite smoke --case CASE_ID` using the exact listed identifier. Write a new focused test or a small independent classroom check that would detect a specified defect.

Add a translation or atom-permutation experiment with symmetry disabled and tight, fixed solver settings. Compare scalar energies first. For gradients, reorder atom rows and account for frame transformations before comparing components.

**Submission:** one implemented check and a coverage table identifying its blind spots. **Exit question:** why can a thousand copies of the same comparison be weaker than three independent tests?

## 10. Week 7 — Derivatives, units, and coordinate frames

### Mathematical error budget

The central finite-difference estimate of a coordinate derivative is

\[
g_i^{FD}(h) = \frac{E(R+h e_i)-E(R-h e_i)}{2h}.
\]

For sufficiently smooth E, truncation error is of order h squared. Energy noise contributes roughly noise divided by h. Reducing h indefinitely eventually makes the derivative worse. SCF error and changes of solution branch can dominate before floating-point roundoff does.

Read [the gradient directory](../src/gradient), [frequency analysis](../src/freq), and [results_json.h](../src/io/results_json.h). The serializer uses 17 significant digits for numbers because finite differences need more information than a rounded human energy table. Output precision preserves information; it does not create physical accuracy.

### A frame-safe introductory experiment

Use a small H2 RHF calculation at a moderate bond length, with the two atoms on an axis and the second atom displaced along the bond. Select `calculation gradient` for the reference and `calculation energy` for displaced geometries. Keep symmetry disabled, the same basis and initial guess, and tightly converged SCF settings.

Let r be the H–H distance. For the central result, obtain the unit bond vector u from the returned `coordinates_bohr`. Project the second atom's gradient onto u:

\[
\frac{dE}{dr} = \mathbf g_2 \cdot \mathbf u.
\]

This scalar is unchanged by a common rigid rotation of the coordinates and gradient. It avoids comparing an input-frame Cartesian component with an automatically oriented output component. Check atom ordering explicitly. If varying both atoms symmetrically, derive the chain rule for that path instead of reusing a one-atom displacement formula without explanation.

If the input displacement h is in Angstrom, multiply it by the repository's Angstrom-to-Bohr conversion factor before using it in the denominator for a derivative in Eh/Bohr. Record that factor from the code. Do not compare Eh/Angstrom directly with Eh/Bohr. Force equals minus the gradient.

### Laboratory and assessment

Use at least four displacement sizes, for example 1e-2 through 1e-5 Angstrom, and two SCF tolerances. Plot absolute disagreement with the analytic projected gradient versus displacement on logarithmic axes. Inspect the central and displaced runs for convergence and consistent electronic states.

**Expected observation:** an intermediate range may show second-order improvement, followed by a plateau or deterioration. Treat these as hypotheses to test; do not fabricate a U-shaped curve if the sampled range does not show one. **Submission:** data, plotting script, unit conversion, and a justified useful step range. **Extension:** repeat for a water directional derivative with explicit frame handling. **Exit question:** why can tighter energy convergence improve a numerical gradient without changing the printed energy?

## 11. Week 8 — Debugging scientific software

### A disciplined diagnosis

Begin with a symptom and at least two competing explanations. For an incorrect gradient, possibilities include units, sign, atom order, coordinate frame, incomplete SCF convergence, or a missing response term. For a wrong Fock matrix, possibilities include tensor layout, repeated-index multiplicity, density convention, or the integrals themselves.

Use this sequence: reproduce; minimize; write down the expected contract; inspect intermediate quantities; discriminate between hypotheses; repair; add a regression; check nearby behavior. A smaller case is valuable only if it retains the failure mechanism.

Read [fock_accumulate.h](../src/integrals/fock_accumulate.h) and its test. Explain why cases with all distinct indices do not cover i = j, k = l, or identical index pairs. A defect in a symmetry factor can vanish in one class of tensors and dominate another.

### Laboratory

The instructor supplies a small intentionally faulty classroom script, separate from the production code. Suitable defects include an omitted factor of two in a closed-shell density, a gradient sign error, a Bohr/Angstrom mismatch, or accidental reuse of the same output filename for two geometries. Give students the symptom without the injected change.

Students produce a failing test before the repair, then show that the repaired script passes that test and a second independent check. For a density-factor defect, electron count through trace(P S) is useful under the stated spin-summed convention. A molecular energy alone is harder to localize.

Introduce debugger breakpoints and matrix summaries where useful. Print dimensions, norms, minima, maxima, and finite-value counts before dumping huge matrices. Never hide a solver failure by replacing its output with zero or widening tolerances without an explanation.

### Expected observations and assessment

The best reproducer may be a two-by-two matrix rather than a molecule. The most useful intermediate quantity is the first one that violates a contract, not necessarily the final number that looks wrong.

**Submission:** symptom, hypotheses, discriminating experiment, minimal reproducer, repair, and regression. **Exit question:** what evidence would distinguish a bad integral engine from bad Fock accumulation?

## 12. Week 9 — C++ design and safe scientific refactoring

### The C++ students actually need

Introduce `const`, references, value ownership, `std::vector`, namespaces, headers, source files, and `std::expected`. Relate them to Python ideas, while explaining where Python intuition fails: C++ references and views can outlive their owners, and a matrix expression can alias its destination.

Use [core types](../src/base/types.h) for `Shell`, `ContractedView`, and `Calculator`. A `ContractedView` references a parent shell; the shell's lifetime is part of correctness. Discuss resource acquisition is initialization (RAII) as deterministic resource lifetime, useful for memory, files, and temporary state. No manual-memory exercise is needed before students can read these interfaces.

Compare a pure function of explicit matrices with a method that mutates `Calculator`. Pure functions can be easier to test and reason about; workflow state still needs an owner. The design goal is to make assumptions visible, not to eliminate every stateful object.

### Laboratory: a small proposed improvement

Choose one bounded classroom change: improve a diagnostic for malformed input; extract a small calculation behind an explicit interface; or document and test a previously implicit unit/shape contract. Confirm that the behavior is actually missing before implementing it. Keep numerical algorithm changes separate from mechanical refactoring.

Before editing, record the existing behavior and one numerical invariant. After editing, inspect the diff, run the relevant test, and exercise the failure path. A refactor should preserve intended behavior; a bug fix should explain the intentional difference.

Use Git in the student fork or course checkout. Make one coherent commit and exchange it for review. The reviewer must explain the scientific contract, not merely comment on formatting. Do not edit generated C++ as the durable source of a fix; Week 13 explains why.

### Expected observations and assessment

A short change may require more explanation of its contract than of its syntax. A function with fewer lines is not automatically clearer if it hides units or dependencies.

**Submission:** patch, focused validation, and a two-paragraph review description stating the problem, resulting behavior, and limits. **Exit question:** which changes require numerical regression even when the algebra appears unchanged?

## 13. Week 10 — Maintaining a dependency DAG, builds, and CI

### 13.1 Builds are part of the scientific implementation

A research executable depends on more than its source files. Compiler options, generated sources, external libraries, compile definitions, and runtime resources all affect what is built and what can run. Distinguish configure, compile, link, and execute failures.

Read [CMakeLists.txt](../CMakeLists.txt), [the CI workflow](../.github/workflows/cmake-multi-platform.yml), [the strict check runner](../tests/run_unlicensed_checks.py), and [build contracts](BUILD_CONTRACTS.md). The project separates unlicensed checks from licensed molecular validation. A skipped licensed job supplies no evidence about the missing molecular calculations.

The build-contract checker reads CMake's evaluated File API codemodel and CTest inventory. This is stronger than searching CMake text for a filename: helper functions and transitive dependencies can change the effective graph. Structural checks and numerical oracle execution answer different questions and both can be necessary.

### 13.2 What is a dependency DAG, and why maintain one?

A directed acyclic graph (DAG) represents dependencies without a directed cycle. For this lesson, a node is a software module or build target, and an edge **A → B means A depends on B**. Following arrows takes us from a consumer toward the facilities it needs. A cycle such as A → B → C → A means the proposed modules cannot be understood as independent layers under that dependency relation.

Distinguish three graphs before drawing conclusions:

| Graph | Nodes and edges | Question it answers |
|---|---|---|
| Module dependency graph | Modules and their use of other modules | Can lower-level numerical facilities be reused without importing higher-level workflows? |
| Build dependency graph | CMake targets and their prerequisites | What must be built, and which policies and dependencies propagate to a consumer? |
| Runtime task or call graph | Operations or functions and their execution relationships | What happens during a calculation? |

An SCF iteration is a repeated numerical process. Its repetition is not an architectural cycle. The software can run an iterative solver while its module dependency graph remains acyclic. Similarly, a runtime callback can be supplied through a low-level interface without requiring the interface's module to depend on the concrete high-level implementation.

Maintaining a DAG matters in scientific software because research features often begin as convenient calls into an existing method. A generic orbital solver placed inside CASSCF can make an unrelated SCF method depend on CASSCF. A reusable derivative primitive placed beside a complete MP2 workflow can create dependencies in both directions. Over time these edges make small tests harder to build, extend compilation time, complicate compile policies, and obscure which scientific assumptions a reusable component actually needs.

The goal is a defensible dependency direction: workflows compose numerical services; services use operators and primitives; primitives do not import the workflows that happen to call them. Acyclicity alone is insufficient—a graph can be acyclic and still contain an unwanted dependency. We also need rules about **which nodes a consumer may reach**.

### 13.3 Read the generated Planck DAG

![Planck module dependency DAG, with callers above callees and correlated-method nodes forbidden to DFT shown in red](posthf_dft_boundary_dag.svg)

**Figure 1. Planck's generated module dependency DAG.** This is the existing [SVG diagram](posthf_dft_boundary_dag.svg) accompanying [the DFT/post-HF boundary analysis](POSTHF_DFT_BOUNDARY.md). Open the SVG directly to inspect labels at full size. Arrows point from consumers to dependencies. Grey nodes are executables, green nodes are DFT components, the yellow node is the HF workflow compiled by consumers, blue nodes are libraries (including `opt_freq`), and red nodes identify correlated-method components that the DFT targets must not reach.

The important reading exercise is to follow complete paths, not just arrows leaving an executable. The intended contract is that `planck-dft` cannot reach CASSCF/CI, CC, or `planck_cc_generated`, even through an intermediate library. The HF and MPI workflows may use these methods. MP2 support and AO-to-MO transforms are allowed on the DFT side; their location under `post_hf/` does not itself make them forbidden.

The diagram is produced by [render_boundary_dag.py](render_boundary_dag.py). It combines CMake File API library dependencies with symbol-based relationships from `nm` for code still compiled by consumers. It collapses serial/OpenMP/MPI policy variants into module nodes, checks the resulting graph for cycles, and performs a **transitive reduction** for readability. If A depends on C both directly and through B, the reduced drawing can omit A → C while retaining A → B → C. Reachability is preserved; the drawing does not list every original build edge.

This is a measured architectural view with limits. External dependencies are omitted, collapsed policy variants hide policy details, and symbol analysis does not capture every header-only, inline, or indirect runtime relationship. The accompanying boundary analysis explicitly identifies remaining header-level dependencies. Treat the SVG as a snapshot and navigation aid, and inspect the underlying graph and source for the property being asserted. The present note reuses the existing generated SVG; it does not claim that the figure has been regenerated for every later edit.

### 13.4 How Planck removed architectural cycles

Use these concrete changes from the boundary analysis to teach the distinction between scientific functionality and its original directory location:

| Original dependency problem | Design change | Reusable engineering lesson |
|---|---|---|
| SCF used generic augmented-Hessian and orbital-rotation routines housed in CASSCF | Move the routines into SCF solver facilities that CASSCF can also use | Place shared numerical algorithms below their workflows |
| Gradient code called MP2 workflows, while MP2 gradients needed gradient primitives | Move MP2 workflow wrappers to the MP2 side and expose the shared gradient primitive | Separate primitive derivatives from method orchestration |
| SCF used the orbital Hessian, which called Fock builders housed in the SCF loop implementation | Extract Fock-building operations into `scf/fock_build.{h,cpp}` | Separate operator evaluation from the solver that iterates it |
| Input parsing needed a concrete libxc name resolver | Accept an optional resolver supplied by the DFT/MPI front ends | Pass specialized behavior through an interface instead of importing the high-level provider |
| FCIDUMP output constructed transformed integrals itself | Accept an `MOERIBuilder` supplied by the HF driver | Keep output representation separate from expensive scientific preparation |

For each row, ask students to draw the old and new edges. For example, the intended repaired relationship is conceptually:

```text
Before:
SCF loop -> orbital Hessian -> SCF loop's Fock implementation

After:
SCF loop -> orbital Hessian -> Fock operators
SCF loop -------------------> Fock operators
```

The scientific operations need not change when their ownership changes. Nevertheless, verify numerical behavior: moving an implementation into a library can change its compile flags, macros, linked engine variants, or object lifetime. An architecture improvement is not evidence by itself that the same scientific computation still runs.

Do not break a cycle merely by renaming a directory, hiding an edge behind a broad archive, or suppressing its display. If two components truly have inseparable responsibilities, reconsider the module boundary. Where there is a shared primitive, extract it with an explicit contract. Where only specialized behavior is required, consider a callback or interface whose types belong to the lower layer.

### 13.5 A maintenance workflow for every development change

Treat dependency structure as a maintained property of the code, not a diagram drawn once for a presentation.

1. **Record the baseline.** Name the source revision, configured build, target selection, compile policies, and graph extraction method. Use current build metadata and live objects; stale artifacts can create misleading edges.
2. **State the intended edge change.** Identify the caller, the new dependency, and why the caller needs it. Check whether adding A → B would close a path B → … → A, or make a protected consumer reach a forbidden component.
3. **Choose the ownership before the build wiring.** Decide whether the new code is a primitive, reusable operator, solver, or workflow. Extract shared facilities or introduce an explicit interface where appropriate.
4. **Implement a small slice.** Update source ownership and target dependencies together. Preserve compatible compile policies. Avoid combining a numerical-method change with a broad architecture refactor.
5. **Check structure automatically.** Detect cycles in the chosen module graph and enforce forbidden reachability on the evaluated build graph. Check direct source compilation as well as library dependencies.
6. **Check scientific behavior independently.** Run the relevant kernel oracle and molecular regression where applicable. A graph check cannot detect a sign error; an energy check cannot demonstrate that an unwanted dependency was removed.
7. **Refresh the teaching view and review the graph difference.** Regenerate the figure from a qualified build when dependencies change. Review added and removed paths, then record what was measured and what remains outside the graph model.

With consumer-to-dependency arrows, dependency-first compilation proceeds in reverse topological order. Students should state the arrow convention before using “topological order”; some build tools draw prerequisite arrows in the opposite direction.

For a configured and built tree with the required File API reply, `compile_commands.json`, and object/archive files, the existing generator can write a separate classroom snapshot:

```bash
mkdir -p course-work/week10
python3 docs/render_boundary_dag.py build course-work/week10/module-dag.svg
```

The current script assumes a build directory directly under the repository when deriving the source path and uses `nm` output and compile metadata. Inspect those assumptions before applying it to another layout or toolchain. Do not interpret an incomplete extraction as proof that the missing dependencies do not exist.

### 13.6 Turn the architecture rule into an executable contract

Read `reachable`, `compiled_sources`, and `check_dft_boundary` in [check_build_contracts.py](../tests/check_build_contracts.py). Starting at each protected DFT target, the checker traverses transitive build dependencies, examines compiled sources, and rejects forbidden correlated-method sources or the generated-CC target. Checking sources matters because some method implementations are compiled directly by consumers rather than owned by dedicated libraries.

This is stronger than maintaining a list of “allowed files” that can become stale as calls move. It states an architectural property over the evaluated graph. It is also narrower than proving the entire repository has an acyclic module architecture: the boundary check enforces selected reachability rules, while the diagram generator separately rejects cycles in its extracted, collapsed graph.

The classroom change should include both positive and negative tests. [test_dft_boundary_contract.py](../tests/test_dft_boundary_contract.py) accepts legitimate MP2/transform dependencies and rejects direct CC compilation, CASSCF reached through an intermediate library, forbidden FCI in a protected test target, and generated-CC dependencies. These synthetic fixtures show that the guard detects a violation without altering the production build.

```bash
python3 -m unittest discover -s tests -p 'test_dft_boundary_contract.py' -v
```

This command runs structural fixtures and requires CMake and a usable C++ toolchain; it does not validate molecular energies. The full checker can also inspect the real configured build using the prerequisites and commands in [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md). Keep its structural result separate from the numerical tests required for an actual refactor.

### 13.7 Laboratory — audit and maintain the DAG

Inspect the current inventory before selecting tests:

```bash
ctest --test-dir build -N
python3 tests/run_unlicensed_checks.py python --list
python3 tests/run_unlicensed_checks.py native --list
```

An inventory is not a test run. For a lightweight native example, build and run the DIIS conditioning target:

```bash
cmake --build build --target planck-diis-conditioning --parallel 2
./build/planck-diis-conditioning
```

Where a matching CTest is registered, select its exact name from the inventory. Explain why a missing executable, an empty selection, or a skipped test must not be reported as a passing numerical check.

Inspect one dependency rule in [check_build_contracts.py](../tests/check_build_contracts.py) and a fixture in [test_build_contracts.py](../tests/test_build_contracts.py). Compare it with the [DFT/post-HF boundary](POSTHF_DFT_BOUNDARY.md): a DFT executable may use MP2-related support without needing the entire coupled-cluster or CI machinery. Do not infer correctness solely from directory names.

### 13.8 Expected observations and assessment

The smallest useful test target may need far fewer dependencies than a production executable. Separate compile policies, such as serial and OpenMP, need consistent ownership and flags across linked components.

Use the two-hour lab for a bounded exercise: 20 minutes reading the SVG and identifying allowed/forbidden paths; 25 minutes drawing the old and repaired Fock-operator dependency; 40 minutes running and examining the boundary fixtures; 20 minutes proposing one additional transitive violation fixture; and 15 minutes recording the evidence. Treat a full graph regeneration or production refactor as follow-up work if the required build is not already available.

**Submission:** an annotated DAG, an explanation of one cycle-removing change, a proposed or implemented boundary fixture, and a table of checks actually run, skipped, or unavailable. Identify at least one dependency the displayed SVG cannot establish. **Exit questions:** why does checking only direct dependencies miss an architectural violation? Why can an acyclic graph still violate a scientific software boundary?

## 14. Week 11 — Performance as an accuracy-controlled experiment

### Complexity and memory

A dense four-index tensor over n basis functions contains n to the fourth values. With eight-byte doubles, raw storage is

\[
M = 8n^4 \text{ bytes}.
\]

At n = 100 this is 0.8 GB in decimal units; at n = 200 it is 12.8 GB. These are estimates for an uncompressed dense tensor, not measured total Planck memory. Symmetry, auxiliary data, working buffers, and representation choices change actual memory use.

Read [the Fock-build interface](../src/scf/fock_build.cpp), [the fused direct path](../src/integrals/fused_fock.h), and [density fitting](../src/post_hf/ri/ri_eri.cpp). Conventional storage reuses computed integrals; direct evaluation contracts contributions without retaining the full dense ERI tensor; RI introduces an auxiliary representation and an approximation to qualify. None is universally fastest at every size.

### Laboratory

Compare `scf_mode conventional` and `scf_mode direct` on instructor-qualified small and medium fixtures. Keep basis, geometry, engine, screening thresholds, SCF tolerances, initial guess, and threads fixed. Verify energy agreement before interpreting timings. Use a Release build for performance measurements.

Record a warm-up separately, then at least five measured runs. Report median and spread, individual observations, iteration counts, machine, and thread settings. Separate end-to-end subprocess time from kernel timing if both are discussed. Startup and file I/O can dominate tiny molecules.

Use an available profiler to identify one costly region. Predict an optimization before implementing anything: what work or data movement would it remove, and what check would preserve correctness? A perfectly acceptable outcome is evidence that the proposed change would target an insignificant fraction of runtime.

### Expected observations and assessment

A memory-saving path can be slower on a small case and essential on a larger one. An apparent speedup caused by fewer iterations, changed thresholds, or a different model is not evidence of a faster equivalent kernel.

**Submission:** benchmark table or plot, accuracy comparison, raw timings, and one evidence-backed recommendation. **Exit question:** when is an asymptotic operation count a poor predictor of wall time?

## 15. Week 12 — Parallelism and reproducibility

### Concepts and source reading

Separate parallelizing independent molecules from parallelizing work within one molecule. Multiple Python worker processes, each launching a multithreaded executable, can oversubscribe the machine. Budget concurrency explicitly. Keep BLAS and Planck thread controls in the experiment record.

Floating-point addition is not associative. A parallel reduction may change summation order and the last digits without violating an accuracy contract. A data race is different: unsynchronized conflicting access is a program defect and can create much larger or intermittent changes. Repeatability alone does not prove race freedom.

Read OpenMP regions in [fused_fock.h](../src/integrals/fused_fock.h), then inspect [mpi_env.h](../src/base/mpi_env.h) as an optional comparison of shared-memory and distributed-memory interfaces. MPI requires a suitable build and is an extension, not a prerequisite for the common laboratory.

### Laboratory

Use the same qualified calculation with 1, 2, and 4 OpenMP threads, within available hardware limits. Keep other threading controlled. Repeat measurements and compare both energy differences and runtime. Define speedup as T1/Tp and efficiency as speedup divided by p. Apply Amdahl's model to explain a plausible ceiling, while recognizing memory bandwidth, scheduling, and synchronization costs.

Then inspect `run_many` in [planck.py](../python/planck.py). In the inspected revision its worker is a nested function passed to `ProcessPoolExecutor`. Standard process-pool tasks must be serializable, and nested functions are normally not picklable. This is a concrete investigation target, not a dependable batching API for the course baseline.

**Proposed extension:** reproduce the serialization failure with a two-item test; move a worker to module scope in a student branch; use a main-entry guard in the calling script; and test result ordering, failure records, timeout behavior, and temporary-file cleanup. Do not claim success from a serial fallback alone. Verify behavior on the platform and start method used in class.

### Expected observations and assessment

Small jobs may slow down with more threads. Low-order numeric differences can be acceptable if justified against the error budget. Large or erratic discrepancies need investigation.

**Submission:** scaling and accuracy results, plus either a process-pool diagnosis or a tested bounded fix. **Exit question:** what would you measure to distinguish oversubscription from insufficient parallel work?

## 16. Week 13 — Generated code and multiple levels of trust

### Concepts and source reading

Planck includes a Python coupled-cluster equation generator. Students do not need to derive high-rank coupled-cluster equations to understand the engineering problem: a compact scientific description is transformed through several representations before becoming executable C++.

Use [the CC generator guide](CCGEN_TEACHING_GUIDE.md), [expression representation](../python/ccgen/expr.py), [Wick operations](../python/ccgen/wick.py), [the C++ emitter](../python/ccgen/emit/planck_tensor_cpp.py), and [kernel registration](../src/post_hf/cc/generated_kernel_registry.cpp).

```text
Scientific operator description
  -> symbolic expansion and contraction
  -> canonical expressions and tensor/index conventions
  -> lowered execution representation
  -> generated C++
  -> compiler and kernel registry
  -> numerical solver
```

A compiler accepting the generated source proves only a limited set of properties. It does not prove that signs, coefficients, spin conventions, or tensor permutations match the intended equations. Likewise, evaluating the same mistaken intermediate representation through two emitters can produce agreement without scientific correctness.

### Laboratory

Choose a tiny example from the generator's existing tests. Trace one expression through representation and emission. Record shape, index domain, sign, and symmetry assumptions at each stage. Use a small direct or independently derived numerical reference where the selected test supplies one.

Classify the evidence in [generation and validation](CCGEN_GENERATION_AND_VALIDATION.md): symbolic identities, representation checks, compilation, emitted-kernel comparisons, and molecular references. Explain which mistakes each layer could miss.

Do not assign an unrestricted high-rank production build as a two-hour lab. Preselect a small example and confirm its runtime before class. Generated output belongs to a particular source and configuration; retain provenance, and fix the generator when regeneration would otherwise discard a manual patch.

### Expected observations and assessment

Generated code expands the testing problem across transformations. It can reduce repetitive hand coding while requiring careful contracts between stages.

**Submission:** a pipeline trace and a validation argument with at least two independent evidence sources. **BTech extension:** investigate deterministic generation and dependency invalidation. **MSc extension:** derive a small sign or symmetry identity independently. **Exit question:** when are two agreeing implementations not independent oracles?

## 17. Week 14 — Capstone review and scientific handoff

### Project scope

Projects should be small enough that students can explain every changed line or every measurement. Start topic selection in Week 6, submit a validation plan in Week 8, show a baseline in Week 10, and complete implementation or measurement by Week 13.

| Project | Concrete output | Required evidence | Scope boundary |
|---|---|---|---|
| Reliable experiment runner | Serial runner or qualified parallel extension | Success, failure, ordering, timeout, and provenance checks | No general workflow platform |
| Gradient validation | Reusable directional-derivative study | Step-size and SCF-tolerance sweeps with correct units and frame | One method and a few small molecules |
| Fock-build benchmark | Accuracy-controlled timing and memory investigation | Equivalent settings, repeated runs, relevant kernel checks | No unsupported universal speed claim |
| Numerical solver contract | Small test or diagnostic improvement | A failing boundary case and an independent invariant | No wholesale SCF rewrite |
| Build architecture and DAG maintenance | Graph audit and focused dependency fixture | Cycle/reachability reasoning, evaluated graph, and relevant numerical check for a refactor | One boundary; no broad CMake reorganization |
| Generated-kernel audit | Tiny traced expression and independent comparison | Representation and numerical evidence | No high-rank production solver implementation |

All these are proposed classroom projects. Inspect the baseline before deciding which behavior still needs implementation.

### Final handoff

Submit a question or problem statement, source revision, patch or scripts, exact commands, fixtures, results, tests, interpretation, and limitations. Another pair should reproduce the central result from the submitted instructions without oral help. Record their difficulties and revise the handoff.

In the presentation, require a live explanation of one design decision, one numerical assumption, one failure mode, and one boundary the tests do not cover. Students should be able to answer: “What evidence would make you retract your conclusion?”

### Capstone rubric

| Criterion | Share of capstone mark | Strong evidence |
|---|---|---|
| Scientific and numerical reasoning | 30% | Correct conventions, meaningful tolerance, bounded claims |
| Validation quality | 25% | Independent comparison, failure cases, and visible coverage limits |
| Software design | 20% | Small coherent change, clear interfaces, maintainable implementation |
| Reproducibility | 15% | Complete inputs, environment, commands, and rerun evidence |
| Explanation and review response | 10% | Understandable rationale and reasoned response to criticism |

A smaller, reproducible contribution with credible tests should score higher than a large feature supported only by a successful demonstration.

## 18. Worked engineering case studies

### 18.1 A plausible energy with a broken contract

Suppose two code versions give almost identical RHF energies, but one produces a density with the wrong electron count. The scalar agreement does not rescue the implementation. With the spin-summed density convention used in this course, check trace(P S) against the number of electrons and check orbital orthonormality through C-transpose S C. These are complementary observables, not guarantees of complete correctness.

This is a useful lesson in test selection: choose intermediate invariants that correspond to the mathematics, rather than collecting only more final energies.

### 18.2 A stable log format is not a scientific API

A script that scrapes the first line containing “Total Energy” can accidentally capture the wrong stage of a multistep calculation. Planck's Python front end uses structured JSON, and its regression runner now checks primary numeric metrics from `--json` (via `_json_field`) while retaining human-visible log checks for selected report formatting and tables. Those serve different purposes.

When maintaining a text extractor, test ambiguity explicitly. The current runner contains examples where root tables and SCF iteration tables need distinct patterns. When building new user automation, prefer the structured contract and document any missing fields rather than hiding assumptions in a regular expression.

### 18.3 A refactor that changes floating-point order

Combining loops or changing a reduction tree can preserve symbolic algebra but change rounding. First establish a tolerance that reflects the observable and intended use. Then test kernel quantities, final energies, and sensitive downstream properties where relevant. Do not demand bitwise identity automatically, and do not dismiss every difference as harmless roundoff.

If a tiny orbital change moves a later nonlinear calculation into another basin, record that mechanism. The change may be numerically small at one stage and scientifically material downstream.

### 18.4 A fast path that moves an error budget

Screening can avoid small integral contributions. A larger screening threshold may improve timing while changing the numerical problem's accuracy. Treat threshold selection as part of the experiment: plot observable error against runtime and justify an acceptable region.

The same reasoning applies to DFT grid quality and density fitting. These are excellent extensions after students understand the RHF baseline. Use the project's qualified fixtures and [DFT grid convergence discussion](DFT_GRID_CONVERGENCE.md), and qualify energies and derivatives separately.

## 19. Instructor guidance and likely misconceptions

### 19.1 Scaffolding a mixed BTech/MSc class

Use mixed pairs where practical, but rotate responsibilities so that one student does not permanently become “the coder” and the other “the scientist.” Supply a short glossary, a minimal linear algebra refresher, and guided source-reading prompts. Provide a successful small baseline before asking students to investigate a failure.

For weaker C++ preparation, permit the early practicals in Python and focus the source reading on types and data flow. By Week 9, every student should make or review a small C++-related contract change. For stronger students, increase the independence of validation rather than simply increasing molecule size.

### 19.2 Common misconceptions to address explicitly

| Misconception | Classroom response |
|---|---|
| “It compiled, so it works.” | Compilation cannot establish a scientific equation or runtime resource contract. |
| “It converged, so it is the right answer.” | Convergence is relative to a criterion, model, basis, and possibly a local solution branch. |
| “More printed digits mean more accuracy.” | Separate serialization precision from numerical and physical accuracy. |
| “A reference program is ground truth.” | Match conventions and seek independent evidence; disagreements need diagnosis. |
| “A smaller finite-difference step is always better.” | Examine truncation and energy-noise amplification together. |
| “Every passing CI job means numerical validation ran.” | Inspect test selection, skips, runtime prerequisites, and result inventories. |
| “More threads always help.” | Measure startup, serial work, memory bandwidth, and oversubscription. |
| “A unit test must use a real molecule.” | Tiny synthetic matrices and tensors often isolate defects better. |
| “A mature codebase should be copied without criticism.” | Read current behavior, identify tradeoffs, and support proposed changes with evidence. |

### 19.3 Handling unsuccessful laboratories

Maintain an instructor baseline for each exercise and a small archived result set for infrastructure failures. If a student cannot run a licensed or expensive path, let them analyze the archive and design the next experiment, but record the distinction in assessment. A build failure should become a dependency diagnosis when it serves the lesson; it should not erase an entire numerical-analysis session.

Expected observations throughout this note are teaching hypotheses, not fabricated benchmark results. Students must report what they actually observe and explain discrepancies. The entire semester is not certified by executing the introductory example once.

## 20. Source reading map and practical reference

### 20.1 Read by question

| Question | Primary source |
|---|---|
| How is an input interpreted? | [src/io/io.cpp](../src/io/io.cpp) |
| Who owns options, geometry, and results? | [src/base/types.h](../src/base/types.h) |
| How does the HF workflow coordinate stages? | [src/hf_driver.cpp](../src/hf_driver.cpp) |
| What does orthogonalization or convergence do? | [src/scf/scf.cpp](../src/scf/scf.cpp) |
| How is DIIS made numerically robust? | [src/base/diis_coefficients.h](../src/base/diis_coefficients.h) |
| What does the direct contraction compute? | [src/integrals/fock_accumulate.h](../src/integrals/fock_accumulate.h) and [fused_fock.h](../src/integrals/fused_fock.h) |
| What is the machine-readable result contract? | [src/io/results_json.h](../src/io/results_json.h) and [python/planck.py](../python/planck.py) |
| Where are local numerical tests? | [tests/diis_conditioning.cpp](../tests/diis_conditioning.cpp) and [tests/fock_accumulate.cpp](../tests/fock_accumulate.cpp) |
| Where are executable regression cases? | [tests/regression_cases.json](../tests/regression_cases.json) and [tests/run_regressions.py](../tests/run_regressions.py) |
| What can run without molecular runtime access? | [tests/run_unlicensed_checks.py](../tests/run_unlicensed_checks.py) and [CI.md](CI.md) |
| How is the dependency DAG drawn and maintained? | [render_boundary_dag.py](render_boundary_dag.py), [the SVG](posthf_dft_boundary_dag.svg), and [POSTHF_DFT_BOUNDARY.md](POSTHF_DFT_BOUNDARY.md) |
| How is build architecture enforced? | [tests/check_build_contracts.py](../tests/check_build_contracts.py) and [BUILD_CONTRACTS.md](BUILD_CONTRACTS.md) |
| How does symbolic code become a kernel? | [CCGEN_TEACHING_GUIDE.md](CCGEN_TEACHING_GUIDE.md) and [CCGEN_GENERATION_AND_VALIDATION.md](CCGEN_GENERATION_AND_VALIDATION.md) |

### 20.2 Suggested laboratory report template

```text
Question and prediction:
Scientific model, basis, geometry, and conventions:
Revision, local patch, build, and runtime environment:
Exact inputs and commands:
Observable, units, norm, reference, and tolerance:
Results, including failures and individual timing samples:
Interpretation and competing explanations:
Checks performed and checks not performed:
Reproduction instructions and limitations:
```

### 20.3 Rebuilding this HTML note

The Markdown is the source of truth. This note uses the same repository-local renderer as the Planck Teaching Guide:

```bash
python3 docs/build_teaching_site.py --input docs/PLANCK_SCIENTIFIC_COMPUTING_COURSE.md --output docs/scientific-computing-course.html --title "Scientific Computing with Planck" --subtitle "A 14-week BTech and MSc course in numerical methods, scientific software engineering, and reproducible research."
```

The generated file has embedded styles and a linked contents panel. Like the original guide, mathematical typesetting loads MathJax from a CDN; an offline browser can read the text and code but may display raw mathematical notation. Keep the HTML beside the Markdown and `posthf_dft_boundary_dag.svg` in `docs/` so the diagram and relative repository links resolve. When distributing the HTML, include `posthf_dft_boundary_dag.svg` alongside it; linked source files still require the repository or a corresponding hosted tree.
