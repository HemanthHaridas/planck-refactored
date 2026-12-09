# How CC tensors validate storage before numerical kernels

CC tensors separate checked construction and access from unchecked inner-loop
indexing. Validation remains active in Release builds. Invalid checked operations
produce an error; they do not return a shared dummy value or silently replace an
invalid tensor with an empty one.

This implements the checked-boundary work identified by A4 in the
[infrastructure scope](INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md). Validation is placed
at construction, view binding, solver entry, and generated residual publication.
The fixed-rank and initializer-list `operator()` implementations retain their
existing unchecked Release behavior and `noexcept` signatures.

## API contracts

| Operation | Contract |
| --- | --- |
| `Tensor2D/4D/6D/ND::create(...)` | Returns `std::expected<Tensor, std::string>`. Rejects negative dimensions, dimension-product overflow, storage beyond vector capacity, and mismatched flat data. |
| Existing constructors | Throw `std::invalid_argument` or `std::length_error` for invalid arguments. Valid construction and contiguous row-major layout are unchanged. |
| `validate_storage()` | Checks the current dimensions against the owning vector size. Call again after direct shape/storage mutation. |
| `at(...)` and `set(...)` | Return errors for invalid storage, wrong index count, or out-of-range indices. Rejected writes leave storage unchanged. |
| Vector-index `operator()` | Retains reference-returning source compatibility; invalid input throws an appropriate standard exception. |
| `checked_tensor_view(owner)` | Validates current owning storage before returning a borrowed mutable or const view. |
| `checked_fixed_rank_view<N>(view)` | Validates the rank and available raw-view invariants before binding a fixed-rank view. |
| Fixed-rank and initializer-list `operator()` | Fast, unchecked access in Release. The caller must establish shape, storage, index, and lifetime invariants first. |

Factories report validation failures through `std::expected`; they do not promise
to catch allocation failures such as `std::bad_alloc`. Checked fixed-rank view
reads also validate dimensions, index bounds, and non-null data.

A zero extent represents a valid empty tensor. A default `TensorND` with no
dimensions and no elements is an empty sentinel. An explicitly constructed
zero-rank tensor has one scalar element. Borrowing an empty sentinel always
produces a null data pointer, even when its vector retains reserved capacity, so
it cannot be mistaken for a scalar view.

## Ownership and remaining preconditions

Tensor data and dimensions remain public for compatibility with existing tensor
assembly code. Direct mutations can invalidate a previously checked object.
Revalidate before binding it to a kernel, and never resize an owner while borrowed
views are in use. Encapsulating every writer is separate follow-up work.

Raw-pointer views have no allocation-length or lifetime metadata. Their checks
can validate dimensions, overflow, index bounds, and null pointers, but cannot
prove that an arbitrary non-null pointer addresses the required live allocation.
Prefer checked binding from an owning tensor. The same ownership limitation
applies to a fixed-rank view derived from a raw view.

Unchecked access is deliberately not an error-handling API. Invalid unchecked
access is still undefined behavior in Release; callers needing validation use
the checked operations instead. Adding checked methods does not make arbitrary
external mutation or dangling views safe.

## Solver and generated-kernel boundaries

[Amplitude and denominator access](../src/post_hf/cc/amplitudes.cpp) validates
owner storage when returning views. [Residual access and Jacobi/DIIS updates](../src/post_hf/cc/solver_arbitrary.cpp)
validate reference blocks and independently stored spin sectors before raw
element loops. A validation failure leaves amplitudes and DIIS history unchanged.

[Generated execution](../src/post_hf/cc/generated_arbitrary_runtime.cpp) validates
the amplitude/denominator blocks declared by a bundle before entering residual
kernels. Returned residual tensors are checked before publication. These checks
do not prove the scientific meaning of dimensions, spin labels, or orbital layout;
those contracts remain with the existing shape checks and B1's interface work.

## Verification

[cc_tensor_validation.cpp](../tests/cc_tensor_validation.cpp) is compiled with
`NDEBUG`, as are its production sources, regardless of the surrounding build
configuration. It uses explicit checks instead of assertions. Coverage includes
construction failures, checked reads/writes, invalid views, storage mutation,
legacy exception behavior, empty/scalar distinctions, and amplitude binding.

[cc_arbitrary_solver.cpp](../tests/cc_arbitrary_solver.cpp) additionally checks
malformed reference/sector amplitudes, residuals and denominators; rejection
before invoking generated kernels; malformed kernel outputs; and preservation
of amplitudes/DIIS on failure. Existing indexing and GEMM tests retain independent
valid-path oracles.

```sh
cmake --build build --target planck-cc-tensor-validation planck-cc-tensor-index planck-cc-gemm-contract planck-cc-arbitrary-solver planck-cc-ucc-denominator -j4
ctest --test-dir build --output-on-failure -R '^planck-cc-(tensor-validation|tensor-index|gemm-contract|arbitrary-solver|ucc-denominator)$'
```

Numerical and performance qualification must use matching method/build settings.
For example, `PLANCK_CC_ARBITRARY_LOWER_RANKS=ON` changes the RCCSDT route; a
fixture requiring the determinant-space prototype banner is not a valid routing
check for that configuration. Keep numerical assertions intact and select the
corresponding generated-method fixture.

## Local qualification on 2026-12-05

The five focused CTests above passed with GCC 15 and Release production objects.
The dedicated validation fixture's compile flags were checked to contain
`NDEBUG` for both its source and linked production sources. The 12 unchecked
`operator()` bodies match the source baseline exactly.

The rebuilt `build-blas/hartree-fock` (maximum generated rank 3, arbitrary lower
ranks and UCC off) passed `h2_rccsdt_sto3g`, `lih_rccsdt_sto3g`, and
`water_rccsdt_sto3g`. The rebuilt `build/hartree-fock` (maximum rank 4,
`PLANCK_CC_ARBITRARY_LOWER_RANKS=ON`, `PLANCK_CC_UCC=ON`) passed all six selected
generated-method cases without skips:

```sh
python3 tests/run_regressions.py --build-dir build --suite all --case be_rccsdtq_sto3g --case lih_rccsdt_generated_sto3g --case ch4_rccsdt_generated_sto3g --case b_ucc2_sto3g --case b_ucc3_sto3g --case b_ucc4_sto3g
```

Before/after timing compared the preserved pre-change `build/hartree-fock`
executable with the rebuilt executable on the same machine. Runs used
`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, and
`PLANCK_CC_RANK_TIME=1`, with the repository basis directory. Each executable had
one warm-up per case, followed by five measured runs in alternating order. The
measurement is the sum of the logged per-iteration `t_res` values, not whole-process
startup time. No build or other task from this validation ran concurrently.

| Case | Before median and range, seconds | After median and range, seconds | Iterations | Final total energy, Eh, both executables |
| --- | --- | --- | --- | --- |
| CH4 generated RCCSDT/STO-3G | 0.142; 0.141–0.149 | 0.141; 0.140–0.148 | 14 | -39.8058445189 |
| Be RCCSDTQ/STO-3G | 0.631; 0.627–0.641 | 0.632; 0.629–0.702 | 18 | -14.4036550465 |

The median changes are -0.7% and +0.2%, respectively. They do not establish a
speedup or a universal zero-overhead guarantee: the samples are short, timing is
rounded to milliseconds per iteration, and the rank-4 samples include an outlier.
They show no material residual-time regression on these fixtures, with unchanged
iteration counts and printed energies. Larger workloads, platforms, and MPI were
not performance-qualified by this change.
