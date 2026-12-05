# Supported Planck generator configurations

This implements B6 in [the infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md).

## Problem and discovery

The normal CMake and Python interfaces still accepted two known-defective modes:
raw spin-orbital RCC equations bound to spatial storage, and hand-recognized
dressing. Earlier investigations recorded incorrect correlation energies for both.
Changing their defaults had left the defective paths available to ordinary callers.
The standalone Python emitter still defaulted to unadapted RCC even though CMake
enabled spatial adaptation.

The audit traced these switches through CMake, both standalone generation scripts,
`ccgen.generate.print_cpp_planck`, and generator tests. It also found four molecular
regressions gated on the `PLANCK_CC_SPIN_ADAPT` cache entry. Removing the entry
without migrating those cases would silently skip them. Historical byte pins and
recognized-operator tests required an explicit reproduction boundary.

## Supported behavior

| Entry point | RCC | UCC | Dressing |
| --- | --- | --- | --- |
| CMake | Always spatial/spin-adapted | Opt in with `PLANCK_CC_UCC=ON` | `PLANCK_CC_DRESS_OPERATORS` selects derived dressing; rank-2 and lambda/density retain their existing always-derived rules |
| `print_cpp_planck` | Default; `spin_adapt=True` remains accepted | `ucc=True`; explicit `spin_adapt=False` is valid for UCC | `None`/`none` or `derived` |
| `generate_planck_cc_kernels.py` | Default; `--spin-adapt` remains accepted | `--ucc` | `--dressing none` or `--dressing derived` |
| `generate_ccsdt_cpp.py --planck` | Always spatial | Use the kernel-generation script/API | `--dressing none` or `--dressing derived` |
| `ccgen.cli --format cpp-planck` | Always spatial | Use the kernel-generation script/API | Undressed default |

Explicit unadapted RCC, recognized dressing, and its old `dress_operators=True` /
`--dress-operators` alias fail before equation generation. The kernel script checks
before creating its output directory, including invocations with `--ccsd-t`.
Explicit `ucc=True, spin_adapt=True` also fails before generation. The supported
Wick and diagram equation engines, generic tensor IR, and independent reference
comparisons remain available.

## Migration

CMake consumes and removes valid old cache entries (`PLANCK_CC_SPIN_ADAPT=ON`,
`PLANCK_CC_DRESSING=derived`). They no longer appear as configurable options.
Defective values fail before `project()`, compiler detection, or dependencies:

```sh
# Repair an old cache explicitly. The accepted compatibility entries are removed.
cmake -S . -B build -DPLANCK_CC_SPIN_ADAPT=ON -DPLANCK_CC_DRESSING=derived

# Subsequent configurations only need the supported options.
cmake -S . -B build -DPLANCK_CC_DRESS_OPERATORS=ON
```

The compiler definition `PLANCK_CC_SPIN_ADAPT=1` remains constant for existing
native consumers; it is not a selectable mode. Scientific inputs, solver routing,
equations, thresholds, and generated symbols are unchanged for supported builds.

Python callers should omit RCC's `spin_adapt` argument or pass `True`. Replace
recognized dressing with `dressing="derived"` when requesting supported dressed
kernels. This is an explicit correction to the requested configuration, not a
claim that recognized and derived output are equivalent.

Historical research imports `ccgen.reproduction.print_historical_cpp_planck`.
That API deliberately retains the old defaults and recognized route. Its output
is unsupported for scientific calculations and has no production CMake/CLI
switch. Tests that pin historical bytes or operator-spec behavior use this named
entry point. They do not certify historical kernels as numerically correct.

The regression manifest removes the four obsolete spin-adaptation gates while
retaining genuine opt-in gates, such as arbitrary lower ranks and UCC. The runner
rejects any future `requires_build_option` gate on `PLANCK_CC_SPIN_ADAPT` instead
of silently skipping the case.

## Blast radius

Affected consumers are CMake cache users, Planck emitter API callers, both kernel
CLIs, generator test fixtures, and regression-manifest authors. The default Python
Planck output intentionally changes from defective unadapted RCC to spatial RCC.
Supported CMake generation and explicit supported Python calls retain their output.
Historical investigations must change imports. No licensed resource policy,
checkpoint format, input syntax, or numerical acceptance tolerance changes.

## Validation

The early unlicensed Python gate now includes production configuration and CLI
rejection checks, cache migration, and obsolete regression-gate detection. The
existing independent Wick/diagram and compiler checks remain selected.

Local macOS/GCC 15 qualification on 2026-12-05:

- The strict early Python selection passed 165 tests without skips or expected
  failures. It includes independent Wick/diagram residual and emitted-kernel
  comparisons. The strict generated-C++ selection passed all 16 compiler checks.
- The affected generator selection completed 248 tests: 244 passed and four
  documented historical defects remained expected failures, with no skips.
  This selection covers dressing, tau, historical byte pins, co-inclusion,
  intermediate layouts, RCC/UCC conventions, spatial emission, registry
  compilation, and the existing spatial numerical reference checks.
- The broader run exposed stale fixtures. The pre-change and updated generator
  both emitted the exact rank-4 digest `3b145b0cba6edc46…`; its older pin was
  corrected only after that comparison. The CLI fixture now reads a generated
  shard and expects spatial output by default. The registry fixture provisions
  its required lambda/density headers. An unchanged tau assertion already passed
  on the baseline, so its stale expected-failure marker was removed. Numerical
  reference values and tolerances were not changed.

- Primary CMake configuration consumed the old valid cache entries and preserved
  rank-4 CC, UCC, arbitrary lower ranks, derived dressing, MPI, and OpenMP. The
  `ccgen-planck-kernels` target completed with one job. All 106 generated files
  and eight native compile/link command files matched the saved baseline exactly.
  No native source changed, so the existing binaries were used for numerical checks.
- Eleven molecular cases passed without skips: `be_rccsdtq_sto3g`,
  `ch4_rccsdt_generated_sto3g`, `lih_rccsdt_generated_sto3g`,
  `h6_rccsdtq_lambda_sto3g`, `b_ucc2_sto3g`, `b_ucc3_sto3g`, `b_ucc4_sto3g`,
  `water_spherical_ccsd_sto3g`, `be_ccsd_spherical_631gd`,
  `water_rccsd_t_sto3g`, and `oh_uccsd_lambda_631g`. The first four are the cases
  whose obsolete cache gates were removed; they all executed after those cache
  entries ceased to exist.

Hosted CI qualification remains separate.
