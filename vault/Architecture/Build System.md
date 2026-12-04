---
name: Build System
description: CMake configuration, dependencies, compile flags, and basis set installation
type: architecture
priority: medium
include_in_claude: true
tags: [build, cmake, dependencies]
---

# Build System

## CMake Setup

- CMake 3.5+, C++23 required, extensions disabled
- Source files collected via `file(GLOB ...)` per module dir — adding a new source file requires re-running `cmake ..`
- Two primary targets: `hartree-fock`, `planck-dft`

## Dependencies

| Dep | How acquired | Type |
|-----|-------------|------|
| Eigen 3.4.0 | `FetchContent` | Header-only, never compiled separately |
| libmsym | `ExternalProject_Add` | Static archive, point-group detection |
| libxc | `ExternalProject_Add` | Static archive, XC functionals; only linked to `planck-dft` |
| libecpint | `ExternalProject_Add` | Static archive, ECP integrals; linked to every target via a global `link_libraries`. Built with Planck's C++ compiler (libc++ vs libstdc++ would not link). Pinned to upstream v1.1.0 (`d7966f19`), which carries PR #81 (kernel constants and derivative accuracy) and per-thread caches, so `ecp.cpp` shares one `ECPIntegral` across threads (robashaw/libecpint#82, closed) |

| simple-dftd3 1.7.0 | `ExternalProject_Add` | Static Fortran archive (+ mctc-lib 0.7.0), D3 dispersion; needs a Fortran compiler |
| dftd4 4.3.1 | `ExternalProject_Add` | Static Fortran archive (+ multicharge), D4 dispersion; finds simple-dftd3's installed mctc-lib (same 0.7.0), so one copy is linked |

These are fetched and built at pinned versions. Two system libraries are
required, as in ORCA: OpenSSL (licensed Boys core) and BLAS/LAPACK
(`find_package(BLAS/LAPACK REQUIRED)`, linked globally; Accelerate on macOS
by default, OpenBLAS in CI, `-DBLA_VENDOR` to choose). dftd4 links the same
BLAS/LAPACK. Eigen's matrix products go to that BLAS (`PLANCK_EIGEN_BLAS`,
default on, defines `EIGEN_USE_BLAS` globally next to
`EIGEN_DONT_PARALLELIZE`; `OFF` is the pure-Eigen reference build). On Linux
use the OpenMP OpenBLAS (`libopenblas-openmp-dev`), which runs serially inside
Planck's parallel regions. See `docs/ERI_FOCK_BLAS_SCOPE.md` B1.

## OpenMP

`USE_OPENMP` is ON by default. If `find_package(OpenMP)` succeeds, `OpenMP::OpenMP_CXX` is linked and `USE_OPENMP` is defined, activating `#pragma omp parallel` in ERI inner loops and finite-difference Hessian.

## CUDA

Opt-in via `-DUSE_CUDA=ON`. Routes through `gpu/` subdirectory (not in main codebase).

## Basis Path

Configure step generates `src/base/basis.h` from `src/base/basis.h.in`. The generated header provides `get_basis_path()` so runtime basis-set loading resolves without hard-coded paths. Basis sets installed to `share/basis-sets/`.

Available basis sets: `sto-3g`, `3-21g`, `6-31g`, `6-31g*` (in `basis-sets/`).

## Build Commands

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
# Binaries: build/hartree-fock, build/planck-dft
```
