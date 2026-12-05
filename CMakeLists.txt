cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Use an out-of-source build: cmake -S . -B build")
endif()
project(planck LANGUAGES CXX)

# Default to an in-tree install/ directory for local dev builds, but only when
# the user hasn't asked for a real prefix. CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT
# is set by CMake itself right after project(), before anything else can read or
# consume CMAKE_INSTALL_PREFIX, and is the standard way to tell "user passed
# -DCMAKE_INSTALL_PREFIX=..." apart from "still at CMake's own platform default
# (e.g. /usr/local)". This must run before ANY other use of CMAKE_INSTALL_PREFIX
# in this file (including resource configuration below) or FetchContent/ExternalProject
# call that might touch it — previously this override ran unconditionally and much
# later in the file, discarding any -DCMAKE_INSTALL_PREFIX the user passed and
# leaving BASIS_INSTALL_PATH computed from the wrong prefix.
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX ${CMAKE_CURRENT_SOURCE_DIR}/install)
endif()

include(CTest)

# C++ standard settings
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default to -O3 when no CMAKE_BUILD_TYPE is set. Debug/RelWithDebInfo/etc.
# keep their standard flags so debugging and profiling builds aren't clobbered.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O3>)
endif()

message(STATUS "Building on : ${CMAKE_SYSTEM_NAME} using following compiler flags : ${CMAKE_CXX_FLAGS}")
message(STATUS "CMAKE_INSTALL_PREFIX : ${CMAKE_INSTALL_PREFIX}")

# GPU / CUDA acceleration (disabled by default; enable with -DUSE_CUDA=ON)
option(USE_CUDA "Enable CUDA GPU acceleration (requires CUDA toolkit)" OFF)

# Coupled-cluster kernel generation via ccgen.
# PLANCK_CC_MAXORDER sets the highest excitation rank to emit Planck-compatible
# kernels for at build time. All CC methods from CCSD up to the requested
# truncation are generated (e.g. MAXORDER=4 emits ccsd, ccsdt, ccsdtq).
# Valid range: 2..6. Override from the command line:
#   cmake .. -DPLANCK_CC_MAXORDER=4
set(PLANCK_CC_MAXORDER "3" CACHE STRING
    "Max CC excitation rank to generate Planck kernels for (2=CCSD, 3=CCSDT, 4=CCSDTQ, 5=CC5, 6=CC6)")
option(PLANCK_CC_INCLUDE_INTERMEDIATES
    "Emit ccgen intermediate builders in generated CC kernels" OFF)
# Emit genuine spatial (restricted) RCC kernels via the R1.0 spin-adaptation
# instead of raw spin-orbital algebra bound to spatial storage. Without this the
# generated energy carries the 0.25*t2*oovv defect and the correlation energy is
# ~4x wrong (the Be-CCSDTQ defect).
#
# DEFAULT ON since 2026-08-26. It was OFF "for byte-compatibility with the
# historical (defective) emit until Gap B lands" -- Gap B (the rank-4 multi-sector
# t4 SOLVE) has landed and is gated end to end by `be_rccsdtq_sto3g`, so that
# condition is satisfied and the old default only preserved a known-wrong emit.
#
# Leaving it OFF cost a full investigation: every generated-kernel measurement in
# docs/CCGEN_SPIN_ADAPT_DEFAULT.md was taken under the defective emit
# and read as a rank-3 kernel defect. With it ON the generated rank-3 CCSDT kernel
# matches the hand-written path to all ten digits on Be, LiH and CH4. The
# generated-kernel regression cases now require this option, so they skip rather
# than silently measure the defective emit.
#
# Set -DPLANCK_CC_SPIN_ADAPT=OFF only to reproduce that historical emit.
option(PLANCK_CC_SPIN_ADAPT
    "Emit spatial (spin-adapted) RCC kernels instead of the raw spin-orbital defect" ON)
# Global, so every binary that runs the generated RCC kernels (run_rccgen) can
# refuse the defective emit by name instead of returning a wrong energy.
if(PLANCK_CC_SPIN_ADAPT)
    add_compile_definitions(PLANCK_CC_SPIN_ADAPT=1)
else()
    add_compile_definitions(PLANCK_CC_SPIN_ADAPT=0)
endif()
# U5.3: also emit UNRESTRICTED (spin-block resolved) CC kernels alongside the
# restricted ones, as <method>_ucc_planck_generated.cpp. They define distinct
# symbols (U5.0) so both link into one binary, and are reached through
# make_generated_ucc_kernels() rather than the RCC registry.
#
# Default OFF: the UCC TUs roughly triple the generated-kernel compile time (one
# residual per spin block instead of one per rank) and nothing in the default
# build reaches them. Opt in with -DPLANCK_CC_UCC=ON.
option(PLANCK_CC_UCC
    "Also emit unrestricted (spin-blocked) UCC kernels alongside the RCC ones" OFF)
option(PLANCK_CC_ARBITRARY_LOWER_RANKS
    "Also emit rank<4 methods (ccsd/ccsdt) in arbitrary-order spatial form as \
<method>_arbitrary_planck_generated.cpp, for cross-rank .ccamp restart seeds" OFF)
# Rewrite the generated residual to reference dressed CC intermediates and emit
# their build_<name> functions, instead of the flat undressed residual. WHICH
# intermediates is PLANCK_CC_DRESSING's job, below. Costs ~9s at rank 3 / ~62s at
# rank 4 of extra generation time. Forces intermediates off (CSE and dressing share one emission
# channel), and is rejected by the generator alongside --factorize-tau (which no
# CMake option currently sets, so there is nothing to guard here at configure time).
# Applies to BOTH the plain per-method TUs and the arbitrary-order companions
# emitted by PLANCK_CC_ARBITRARY_LOWER_RANKS -- and it must, since the arbitrary
# ones are what the registry actually executes (rank >= 4, or rank 3 with that
# option). This comment previously claimed the companions "stay undressed",
# describing a V1.3.1 suppression that V1.3.2 removed by method-suffixing every
# builder (`build_tau_ccsdtq`); it was stale and cost an investigation. Verified
# 2026-08-28: `--arbitrary-lower-ranks --dressing derived` emits 119 build_W call
# sites into ccsd_arbitrary_planck_generated.cpp against 0 undressed.
# Default OFF so the default build stays byte-identical. The `derived` route is
# validated end to end (CH4 2e-10, LiH exact, 3.12x/3.61x wall-clock -- W4/W5,
# docs/CCGEN_WIRING_THE_DERIVATION_ROUTE.md); `recognized` is retired and wrong.
option(PLANCK_CC_DRESS_OPERATORS
    "Emit dressed CC kernels (W/tau intermediates) instead of the flat residual" OFF)
# W4.2b: WHICH dressed-operator route, when dressing is on. Mirrors the emitter's
# one --dressing axis rather than adding a second boolean here:
#   recognized -- hand-seeded Stanton-Gauss fingerprints (retired route)
#   derived    -- the factorizer, deriving operators from each term's own
#                 contraction tree (docs/CCGEN_TWO_DRESSING_ROUTES.md)
# Ignored unless PLANCK_CC_DRESS_OPERATORS=ON. `derived` is the default because
# `recognized` is RETIRED and produces wrong kernels (52% short on Be/STO-3G, five
# failed fix attempts -- docs/CCGEN_DRESSING_AND_SPIN_ADAPTATION.md). It defaulted
# to `recognized` "to keep dressing's historical meaning" until 2026-08-28, which is
# the same reasoning that made PLANCK_CC_SPIN_ADAPT=OFF ship a ~4x wrong energy:
# a default preserving historical rather than correct behaviour. Set
# -DPLANCK_CC_DRESSING=recognized only to reproduce that retired emit.
set(PLANCK_CC_DRESSING "derived" CACHE STRING
    "Dressed-operator route when PLANCK_CC_DRESS_OPERATORS=ON (recognized|derived)")
set_property(CACHE PLANCK_CC_DRESSING PROPERTY STRINGS recognized derived)
if(PLANCK_CC_DRESS_OPERATORS AND
   NOT PLANCK_CC_DRESSING STREQUAL "recognized" AND
   NOT PLANCK_CC_DRESSING STREQUAL "derived")
    message(FATAL_ERROR
        "PLANCK_CC_DRESSING must be 'recognized' or 'derived', got '${PLANCK_CC_DRESSING}'")
endif()
set(PLANCK_CC_INTERMEDIATE_THRESHOLD "5" CACHE STRING
    "Min usage count for extracted ccgen intermediates")
# ccgen equation-generation engine. 'diagram' is canonical-by-construction and
# ~200x faster at high rank (CCSDTQ ~4s vs ~600s for 'wick'), residual-equal to
# 'wick' (gated by the wick-vs-diagram equality test in
# python/ccgen/tests/test_regressions.py). Default 'diagram' so a MAXORDER=4
# build finishes in seconds instead of minutes.
set(PLANCK_CC_ENGINE "diagram" CACHE STRING
    "ccgen generation engine: diagram (default, fast) or wick (textbook)")
# OpenMP collapse depth for the generated CC residual nests, passed to ccgen as
# CCGEN_OMP_COLLAPSE. 3 is the measured value (docs/CCGEN_GENERATED_CC_COST.md: 3.22x at
# 4 threads, energies bitwise identical at 1/2/4/8 threads); 0 emits no pragma.
set(PLANCK_CC_OMP_COLLAPSE "3" CACHE STRING
    "OpenMP collapse depth for generated CC kernels (0 = unthreaded)")
if(NOT PLANCK_CC_OMP_COLLAPSE MATCHES "^[0-9]$")
    message(FATAL_ERROR
        "PLANCK_CC_OMP_COLLAPSE must be a single digit, got '${PLANCK_CC_OMP_COLLAPSE}'")
endif()

if(NOT PLANCK_CC_MAXORDER MATCHES "^[2-6]$")
    message(FATAL_ERROR
        "PLANCK_CC_MAXORDER must be an integer in [2, 6]; got '${PLANCK_CC_MAXORDER}'")
endif()

if(NOT PLANCK_CC_ENGINE MATCHES "^(diagram|wick)$")
    message(FATAL_ERROR
        "PLANCK_CC_ENGINE must be 'diagram' or 'wick'; got '${PLANCK_CC_ENGINE}'")
endif()

# Build the ccgen method list up to PLANCK_CC_MAXORDER.
# Rank -> method name mapping follows ccgen's standard CC level strings.
set(_planck_cc_method_by_rank "ccsd" "ccsdt" "ccsdtq" "cc5" "cc6")
set(PLANCK_CC_METHODS "")
math(EXPR _planck_cc_method_count "${PLANCK_CC_MAXORDER} - 2")
foreach(_rank_index RANGE 0 ${_planck_cc_method_count})
    list(GET _planck_cc_method_by_rank ${_rank_index} _planck_cc_method)
    list(APPEND PLANCK_CC_METHODS ${_planck_cc_method})
endforeach()

# OpenMP support (enabled by default; pass -DUSE_OPENMP=OFF to disable)
option(USE_OPENMP "Enable OpenMP parallelism" ON)
if(USE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        message(STATUS "OpenMP : Found (${OpenMP_CXX_VERSION})")
    else()
        message(WARNING "OpenMP : Requested but not found — building without it")
    endif()
else()
    message(STATUS "OpenMP : Disabled")
endif()

include(FetchContent)
set(FETCHCONTENT_QUIET TRUE)
# Dependencies must not publish configuration-specific paths into a user registry.
set(CMAKE_EXPORT_NO_PACKAGE_REGISTRY ON)

find_package(Python3 COMPONENTS Interpreter)

# Source directory
set(SRC_DIR ${CMAKE_SOURCE_DIR}/src)

# Build-tree resources are independent of the installation prefix. Licenses are
# provisioned by the developer/CI, never copied or installed by CMake.
set(PLANCK_BUILD_RUNTIME_DIR "${CMAKE_BINARY_DIR}/runtime" CACHE PATH
    "Build-tree license.json and boys_cache directory (not an environment override)")
get_filename_component(PLANCK_BUILD_RUNTIME_DIR "${PLANCK_BUILD_RUNTIME_DIR}" ABSOLUTE)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/basis-sets DESTINATION share COMPONENT RuntimeData)

# A unique include namespace prevents ignored headers left by older builds from
# shadowing configured paths, including quoted includes from src/base/types.h.
set(PLANCK_CONFIG_INCLUDE_DIR "${CMAKE_BINARY_DIR}/generated/include")
configure_file(cmake/paths.h.in "${PLANCK_CONFIG_INCLUDE_DIR}/planck/config/paths.h" @ONLY)
foreach(header base/basis lookup/loader/license_path lookup/loader/cache_path)
    get_filename_component(name "${header}" NAME)
    configure_file("${SRC_DIR}/${header}.h.in"
        "${PLANCK_CONFIG_INCLUDE_DIR}/planck/config/${name}.h" @ONLY)
endforeach()
include_directories(BEFORE "${PLANCK_CONFIG_INCLUDE_DIR}")
include(cmake/PlanckDependencySources.cmake)

# Boys-function license-gate loader (src/lookup/loader/) needs OpenSSL EVP for
# Ed25519 signature verification and AES-256-GCM decryption. Linked globally
# rather than per-target, since LOOKUP_SRC already reaches 37 targets and this
# avoids per-target target_link_libraries surgery.
find_package(OpenSSL REQUIRED)
if(BUILD_TESTING)
    # Resource discovery and signature verification need no scientific dependencies.
    add_executable(planck-resource-paths tests/resource_paths.cpp
        ${SRC_DIR}/lookup/loader/license.cpp ${SRC_DIR}/lookup/loader/signing_key.cpp)
    target_include_directories(planck-resource-paths PRIVATE ${SRC_DIR})
    target_link_libraries(planck-resource-paths PRIVATE OpenSSL::Crypto)
    install(TARGETS planck-resource-paths RUNTIME DESTINATION bin
        COMPONENT BuildIsolationTests EXCLUDE_FROM_ALL)
    if(Python3_Interpreter_FOUND)
        add_custom_target(planck-dependency-sources)
        add_test(NAME planck-dependency-sources
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_dependency_sources.py)
        add_test(NAME planck-resource-paths
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_resource_paths.py
                --executable $<TARGET_FILE:planck-resource-paths>
                --build-dir ${CMAKE_BINARY_DIR} --runtime-dir ${PLANCK_BUILD_RUNTIME_DIR}
                --source-dir ${CMAKE_SOURCE_DIR})
    endif()
endif()
link_libraries(OpenSSL::Crypto)

# BLAS and LAPACK are required, as in ORCA: Accelerate on macOS, a system
# OpenBLAS or reference LAPACK elsewhere (Debian/Ubuntu: libopenblas-openmp-dev).
# Pick another with -DBLA_VENDOR=... (FindBLAS vendors). dftd4 links the
# same libraries (it needs LAPACK for its EEQ charges).
if(APPLE AND NOT DEFINED BLA_VENDOR)
    set(BLA_VENDOR Apple)
endif()
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
link_libraries(LAPACK::LAPACK BLAS::BLAS)

# Extract a private Eigen tree from the shared pinned archive cache.
planck_eigen_source(PLANCK_EIGEN_SOURCE_DIR)
FetchContent_Declare(eigen SOURCE_DIR "${PLANCK_EIGEN_SOURCE_DIR}")
# Eigen reads the same BUILD_TESTING switch as Planck and would register its
# own (never built) tests in Planck's CTest tree. A normal variable shadows the
# cache entry for Eigen's scope only.
set(_planck_build_testing ${BUILD_TESTING})
set(BUILD_TESTING OFF)
fetchcontent_makeavailable(eigen)
set(BUILD_TESTING ${_planck_build_testing})

# Run Eigen's GEMMs serially on the calling thread. This code owns its own
# OpenMP parallelism at the ERI/Fock level; letting Eigen spawn a second thread
# pool nests against ours and oversubscribes the cores. Disabling it measured
# ~26% faster on 8-thread conventional RHF (water dimer/cc-pVTZ), energies
# bit-identical. ponytail: global define, revisit only if a hot path is proven
# GEMM-bound and would benefit from parallel Eigen in its own scope.
add_compile_definitions(EIGEN_DONT_PARALLELIZE)

# Eigen's matrix products through the required BLAS (docs/ERI_FOCK_BLAS_SCOPE.md
# B1): RI-JK SCF 1.6x and CCSD iterations 1.4x on Accelerate, nothing slower,
# energies equal to every printed digit. Global, so every translation unit
# (the generated CC library included) agrees on Eigen's product path. OFF gives
# the pure-Eigen reference build. On Linux use an OpenMP OpenBLAS
# (libopenblas-openmp-dev): it runs serially inside Planck's parallel regions,
# where the pthreads build would oversubscribe the cores.
option(PLANCK_EIGEN_BLAS "Route Eigen's matrix products through BLAS (EIGEN_USE_BLAS)" ON)
if(PLANCK_EIGEN_BLAS)
    add_compile_definitions(EIGEN_USE_BLAS)
endif()

# External project: libmsym
set(MSYM_INSTALL_DIR ${CMAKE_BINARY_DIR}/external/libmsym/install)
set(LIBXC_INSTALL_DIR ${CMAKE_BINARY_DIR}/external/libxc/install)

# OFF by default so planck-dft runs on any node in a heterogeneous cluster, not
# just ones as new as the build host. See the ENABLE_XHOST note on the libxc
# ExternalProject below. Set -DLIBXC_ENABLE_XHOST=ON only when build host == run
# host and you want libxc tuned for it.
option(LIBXC_ENABLE_XHOST
       "Let libxc compile itself with -march=native/-xHost (NOT portable)" OFF)

include(ExternalProject)

# Pinned external commits. The binaries print them at startup
# (src/io/external_libraries.h), so the pin and the report cannot disagree.
# libmsym was unpinned (default branch); pinned to the commit the existing
# checkout was on, which declares version 0.2.4 in its CMakeLists.
set(LIBMSYM_GIT_TAG 85e47232376a8e735c2a7b5283f40b59b3953db1)
set(LIBMSYM_VERSION 0.2.4)
set(LIBXC_GIT_TAG 4bd0e1e36347c6d0a4e378a2c8d891ae43f8c951)
# Only the binaries' main.cpp files print them, so only they get the
# definitions (a global definition would rebuild every object on a change).
set_source_files_properties(
    ${SRC_DIR}/driver.cpp ${SRC_DIR}/dft/main.cpp ${SRC_DIR}/mpi/main.cpp
    PROPERTIES COMPILE_DEFINITIONS
    "PLANCK_LIBMSYM_VERSION=\"${LIBMSYM_VERSION}\";PLANCK_LIBMSYM_COMMIT=\"${LIBMSYM_GIT_TAG}\";PLANCK_LIBXC_COMMIT=\"${LIBXC_GIT_TAG}\"")

planck_dependency_source(libmsym https://github.com/mcodev31/libmsym.git
    ${LIBMSYM_GIT_TAG} LIBMSYM_SOURCE_DIR)
externalproject_add(
    libmsym
    PREFIX ${CMAKE_BINARY_DIR}/external/libmsym
    SOURCE_DIR "${LIBMSYM_SOURCE_DIR}"
    DOWNLOAD_COMMAND ""
    UPDATE_COMMAND ""
    CMAKE_ARGS 
        -DCMAKE_INSTALL_PREFIX=${MSYM_INSTALL_DIR}
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5
        -DBUILD_SHARED_LIBS:BOOL=OFF 
        -DMSYM_BUILD_EXAMPLES:BOOL=OFF
        -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY:BOOL=ON
)

planck_dependency_source(libxc https://gitlab.com/libxc/libxc.git
    ${LIBXC_GIT_TAG} LIBXC_SOURCE_DIR)
externalproject_add(
    libxc
    PREFIX ${CMAKE_BINARY_DIR}/external/libxc
    # libxc moved off GitHub; the old ElectronicStructureLibrary/libxc path now
    # 404s (and git then prompts for HTTPS credentials, since over HTTPS a 404 is
    # indistinguishable from a private repo needing auth). GitLab is the live
    # home. Pinned to the EXACT commit the existing validated checkout was on
    # (5.0.0-799-g4bd0e1e36), which still exists on GitLab — a URL-only fix with
    # zero version drift, so the DFT wrapper (src/dft/base/wrapper.h) and XC
    # regressions stay on the libxc they were validated against. The previous
    # unpinned default-branch fetch is what drifted onto the dead URL. (Bumping
    # to 6.x/7.x would need a DFT build + regression check first.)
    SOURCE_DIR "${LIBXC_SOURCE_DIR}"
    DOWNLOAD_COMMAND ""
    UPDATE_COMMAND ""
    CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX=${LIBXC_INSTALL_DIR}
        -DBUILD_SHARED_LIBS:BOOL=OFF
        -DBUILD_TESTING:BOOL=OFF
        -DNAMESPACE_INSTALL_INCLUDEDIR:STRING=/
        -DCMAKE_INSTALL_LIBDIR:STRING=lib
        -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY:BOOL=ON
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5
        # libxc's DISABLE_KXC defaults ON -- it compiles out ALL third
        # derivatives (xc_lda_kxc/xc_gga_kxc, XC_FLAGS_HAVE_KXC unset on
        # every functional), and requesting v3rho3 from such a build is a
        # hard exit(1) inside libxc, not an error return. The double-hybrid
        # PT2 gradient's Eq. 33 Term 1 needs f^(3), so turn it on. Additive
        # only: the vxc/fxc paths every existing DFT regression validated
        # are untouched.
        -DDISABLE_KXC:BOOL=OFF
        # libxc's cmake/xhost.cmake defaults ENABLE_XHOST=ON, which on GCC/Clang
        # appends -march=native (Intel: -xHost) to ITS OWN build. libxc.a is then
        # statically linked into planck-dft, so the binary carries whatever
        # instruction set the BUILD host happened to have. On a heterogeneous
        # cluster that is a landmine: build on a newer login/compute node, land
        # on an older one, and planck-dft dies with SIGILL ("Illegal instruction,
        # core dumped") the moment it first calls into libxc -- before any real
        # work, so it looks like a silent no-output failure. hartree-fock is
        # unaffected because it is the one binary that does NOT link libxc, which
        # is exactly why HF passes and DFT fails on the same node.
        #
        # Planck's own build never sets -march (only -O3), so turning this off
        # makes planck-dft as portable as hartree-fock. Anyone wanting the
        # host-tuned build back can set -DLIBXC_ENABLE_XHOST=ON, and should only
        # do so when build host == run host.
        -DENABLE_XHOST:BOOL=${LIBXC_ENABLE_XHOST}
    BUILD_BYPRODUCTS ${LIBXC_INSTALL_DIR}/lib/libxc.a
)

# libecpint (MIT): ECP integrals and derivatives (docs/DEF2_ECP.md).
# Pinned to upstream v1.1.0 (d7966f19, 2026-11-18, branch `main`): carries
# PR #81 (type-2 and quadrature fixes; older releases miss finite differences
# by 4.6e-5 on HI/def2-QZVP, planck-ecp-gradient-fd), fixed Gauss-Legendre
# radial rules, L <= 8, per-thread caches (thread safe again, #82), and no
# Faddeeva/pugixml dependencies.
# Built with Planck's own C++ compiler because its API passes std::vector across
# the boundary (libc++ vs libstdc++ would not link).
set(LIBECPINT_GIT_TAG d7966f196a5276ac0203c8ff0cca547d840ef51d)
set(LIBECPINT_INSTALL_DIR ${CMAKE_BINARY_DIR}/external/libecpint/install)
planck_dependency_source(libecpint https://github.com/robashaw/libecpint.git
    ${LIBECPINT_GIT_TAG} LIBECPINT_SOURCE_DIR)
externalproject_add(
    libecpint_ep
    PREFIX ${CMAKE_BINARY_DIR}/external/libecpint
    SOURCE_DIR "${LIBECPINT_SOURCE_DIR}"
    DOWNLOAD_COMMAND ""
    UPDATE_COMMAND ""
    CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX=${LIBECPINT_INSTALL_DIR}
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5
        -DCMAKE_INSTALL_LIBDIR:STRING=lib
        -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY:BOOL=ON
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DBUILD_SHARED_LIBS:BOOL=OFF
        -DLIBECPINT_BUILD_TESTS:BOOL=OFF
        -DLIBECPINT_BUILD_DOCS:BOOL=OFF
    BUILD_BYPRODUCTS ${LIBECPINT_INSTALL_DIR}/lib/libecpint.a
)
# H_core (src/integrals/ecp.cpp, in INT_SRC) needs it, and INT_SRC is compiled
# into most targets, so link it everywhere rather than per target. Static, so
# targets that never call it pull in nothing.
file(MAKE_DIRECTORY ${LIBECPINT_INSTALL_DIR}/include/libecpint)
add_library(ecpint STATIC IMPORTED GLOBAL)
set_target_properties(ecpint PROPERTIES
    IMPORTED_LOCATION ${LIBECPINT_INSTALL_DIR}/lib/libecpint.a
    INTERFACE_INCLUDE_DIRECTORIES "${LIBECPINT_INSTALL_DIR}/include;${LIBECPINT_INSTALL_DIR}/include/libecpint")
add_dependencies(ecpint libecpint_ep)
link_libraries(ecpint)

# simple-dftd3 (LGPL-3.0-or-later): Grimme D3 dispersion (docs/DISPERSION_D3.md).
# Fetched at build time and never vendored, so no LGPL file enters the tree.
# Fortran, so it needs a Fortran compiler; without one the option switches off
# and `dispersion` inputs fail by name. Its own CMake fetches mctc-lib v0.7.0
# and toml-f v0.5.1 at pinned tags; `fetch` keeps a system copy from being used.
option(PLANCK_WITH_DFTD3 "Build Grimme D3 dispersion via simple-dftd3 (needs Fortran)" ON)
if(PLANCK_WITH_DFTD3)
    include(CheckLanguage)
    check_language(Fortran)
    if(CMAKE_Fortran_COMPILER)
        enable_language(Fortran)
    else()
        message(WARNING "No Fortran compiler found: building without D3 dispersion (PLANCK_WITH_DFTD3=OFF)")
        set(PLANCK_WITH_DFTD3 OFF CACHE BOOL "" FORCE)
    endif()
endif()
if(PLANCK_WITH_DFTD3)
    set(DFTD3_GIT_TAG 84cb7cddd8d6669c4ecd59b06d53e0d373656239) # v1.7.0
    set(DFTD3_INSTALL_DIR ${CMAKE_BINARY_DIR}/external/dftd3/install)
    planck_dependency_source(mctc-lib https://github.com/grimme-lab/mctc-lib.git
        aec7f40ccf1b0dceb9156ae6dc6667fd61206916 MCTC_SOURCE_DIR)
    planck_dependency_source(toml-f https://github.com/toml-f/toml-f.git
        51a26158c6d52bbc59cb482bdd13f00d7fd032a3 TOMLF_SOURCE_DIR)
    # It enables C for its header install; pass ours when given (the system cc
    # may not link). Unset falls back to its own detection.
    set(_dftd3_c_compiler)
    if(CMAKE_C_COMPILER)
        set(_dftd3_c_compiler -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER})
    endif()
    planck_dependency_source(dftd3 https://github.com/dftd3/simple-dftd3.git
        ${DFTD3_GIT_TAG} DFTD3_SOURCE_DIR)
    externalproject_add(
        dftd3_ep
        PREFIX ${CMAKE_BINARY_DIR}/external/dftd3
        SOURCE_DIR "${DFTD3_SOURCE_DIR}"
        DOWNLOAD_COMMAND ""
        UPDATE_COMMAND ""
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=${DFTD3_INSTALL_DIR}
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
            -DCMAKE_INSTALL_LIBDIR:STRING=lib
            -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY:BOOL=ON
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_Fortran_COMPILER=${CMAKE_Fortran_COMPILER}
            ${_dftd3_c_compiler}
            -DBUILD_SHARED_LIBS:BOOL=OFF
            -DWITH_API:BOOL=ON
            -DWITH_OpenMP:BOOL=OFF
            -DWITH_TESTS:BOOL=OFF
            -DBUILD_TESTING:BOOL=OFF
            -Ds-dftd3-dependency-method=fetch
            -DFETCHCONTENT_SOURCE_DIR_MCTC-LIB=${MCTC_SOURCE_DIR}
            -DFETCHCONTENT_SOURCE_DIR_TOML-F=${TOMLF_SOURCE_DIR}
            -DFETCHCONTENT_FULLY_DISCONNECTED=ON
        BUILD_BYPRODUCTS ${DFTD3_INSTALL_DIR}/lib/libs-dftd3.a ${DFTD3_INSTALL_DIR}/lib/libmctc-lib.a
    )
    # Same global link as libecpint: src/dft/dispersion.cpp is in DFT_LIB_SRC,
    # which several test targets compile. The Fortran link language pulls in
    # libgfortran.
    file(MAKE_DIRECTORY ${DFTD3_INSTALL_DIR}/include)
    add_library(mctc_lib STATIC IMPORTED GLOBAL)
    set_target_properties(mctc_lib PROPERTIES
        IMPORTED_LOCATION ${DFTD3_INSTALL_DIR}/lib/libmctc-lib.a
        IMPORTED_LINK_INTERFACE_LANGUAGES Fortran)
    add_dependencies(mctc_lib dftd3_ep)
    add_library(dftd3 STATIC IMPORTED GLOBAL)
    set_target_properties(dftd3 PROPERTIES
        IMPORTED_LOCATION ${DFTD3_INSTALL_DIR}/lib/libs-dftd3.a
        IMPORTED_LINK_INTERFACE_LANGUAGES Fortran
        INTERFACE_LINK_LIBRARIES mctc_lib
        INTERFACE_INCLUDE_DIRECTORIES ${DFTD3_INSTALL_DIR}/include)
    add_dependencies(dftd3 dftd3_ep)
    link_libraries(dftd3)
    # dispersion.cpp, plus the startup library report of the binaries that use it.
    set_property(SOURCE ${SRC_DIR}/dft/dispersion.cpp ${SRC_DIR}/dft/main.cpp ${SRC_DIR}/mpi/main.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS PLANCK_WITH_DFTD3)
endif()

# dftd4 (LGPL-3.0-or-later): Grimme D4 dispersion (docs/DISPERSION_D4.md).
# Fetched at build time like simple-dftd3, and built on top of it: v4.3.1 pins
# the same mctc-lib v0.7.0, so dftd4 finds simple-dftd3's installed copy
# (CMAKE_PREFIX_PATH) and only one mctc-lib is ever linked. multicharge (EEQ
# charges) is fetched by dftd4 itself. BLAS/LAPACK are the ones found above.
option(PLANCK_WITH_DFTD4 "Build Grimme D4 dispersion via dftd4 (needs PLANCK_WITH_DFTD3)" ON)
if(PLANCK_WITH_DFTD4 AND NOT PLANCK_WITH_DFTD3)
    message(WARNING "D4 builds on simple-dftd3's mctc-lib: building without D4 dispersion (PLANCK_WITH_DFTD4=OFF)")
    set(PLANCK_WITH_DFTD4 OFF CACHE BOOL "" FORCE)
endif()
if(PLANCK_WITH_DFTD4)
    set(DFTD4_GIT_TAG 1107ea7c7c2131719e306fd57a5f4a1579e2577e) # v4.3.1
    set(DFTD4_INSTALL_DIR ${CMAKE_BINARY_DIR}/external/dftd4/install)
    planck_dependency_source(multicharge https://github.com/grimme-lab/multicharge.git
        576f499b49eb57f8c2dc1ba6f7017800f1e332d9 MULTICHARGE_SOURCE_DIR)
    planck_dependency_source(mstore https://github.com/grimme-lab/mstore.git
        6a166125738dd2f0edd62afd22c3479d7b8efbeb MSTORE_SOURCE_DIR)
    planck_dependency_source(dftd4 https://github.com/dftd4/dftd4.git
        ${DFTD4_GIT_TAG} DFTD4_SOURCE_DIR)
    externalproject_add(
        dftd4_ep
        PREFIX ${CMAKE_BINARY_DIR}/external/dftd4
        SOURCE_DIR "${DFTD4_SOURCE_DIR}"
        DOWNLOAD_COMMAND ""
        UPDATE_COMMAND ""
        DEPENDS dftd3_ep
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=${DFTD4_INSTALL_DIR}
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
            -DCMAKE_INSTALL_LIBDIR:STRING=lib
            -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY:BOOL=ON
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_Fortran_COMPILER=${CMAKE_Fortran_COMPILER}
            ${_dftd3_c_compiler}
            -DBUILD_SHARED_LIBS:BOOL=OFF
            -DWITH_API:BOOL=ON
            -DWITH_OpenMP:BOOL=OFF
            -DBUILD_TESTING:BOOL=OFF
            -DMCTCLIB_FIND_METHOD=cmake
            -DMULTICHARGE_WITH_TESTS:BOOL=OFF
            -DMULTICHARGE_FIND_METHOD=fetch
            -DMSTORE_FIND_METHOD=fetch
            -DFETCHCONTENT_SOURCE_DIR_MULTICHARGE=${MULTICHARGE_SOURCE_DIR}
            -DFETCHCONTENT_SOURCE_DIR_MSTORE=${MSTORE_SOURCE_DIR}
            -DFETCHCONTENT_FULLY_DISCONNECTED=ON
        # Lists: CMAKE_CACHE_ARGS keeps their semicolons.
        CMAKE_CACHE_ARGS
            -DCMAKE_PREFIX_PATH:STRING=${DFTD3_INSTALL_DIR}
            -DBLAS_LIBRARIES:STRING=${BLAS_LIBRARIES}
            -DLAPACK_LIBRARIES:STRING=${LAPACK_LIBRARIES}
        BUILD_BYPRODUCTS ${DFTD4_INSTALL_DIR}/lib/libdftd4.a ${DFTD4_INSTALL_DIR}/lib/libmulticharge.a
    )
    file(MAKE_DIRECTORY ${DFTD4_INSTALL_DIR}/include)
    # Model the archive dependencies explicitly: Linux linkers must see
    # multicharge before mctc-lib, which supplies its van der Waals radii.
    add_library(multicharge STATIC IMPORTED GLOBAL)
    set_target_properties(multicharge PROPERTIES
        IMPORTED_LOCATION ${DFTD4_INSTALL_DIR}/lib/libmulticharge.a
        IMPORTED_LINK_INTERFACE_LANGUAGES Fortran
        INTERFACE_LINK_LIBRARIES "mctc_lib;LAPACK::LAPACK")
    add_dependencies(multicharge dftd4_ep)
    add_library(dftd4 STATIC IMPORTED GLOBAL)
    set_target_properties(dftd4 PROPERTIES
        IMPORTED_LOCATION ${DFTD4_INSTALL_DIR}/lib/libdftd4.a
        IMPORTED_LINK_INTERFACE_LANGUAGES Fortran
        INTERFACE_LINK_LIBRARIES "multicharge;mctc_lib"
        INTERFACE_INCLUDE_DIRECTORIES ${DFTD4_INSTALL_DIR}/include)
    add_dependencies(dftd4 dftd4_ep)
    link_libraries(dftd4)
    set_property(SOURCE ${SRC_DIR}/dft/dispersion.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS PLANCK_WITH_DFTD4)
endif()

# Collect sources automatically
file(GLOB BASE_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/base/*.h
    ${SRC_DIR}/base/*.cpp
)

# Collect sources automatically
file(GLOB IO_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/io/*.h
    ${SRC_DIR}/io/*.cpp
)

# Collect sources automatically
file(GLOB LOOKUP_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/lookup/*.h
    ${SRC_DIR}/lookup/*.cpp
)

# Boys-function license-gate loader: not a recursive glob (no precedent for
# that in this file, and it would silently pull in src/lookup/keys/, which
# must never be compiled). orchestrator.cpp defines
# HartreeFock::Lookup::boys()/boys_vec(), dispatching through the
# license-gated dlopen'd library; boys.h (declarations only) stays in the
# plain LOOKUP_SRC glob above.
file(GLOB LOOKUP_LOADER_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/lookup/loader/*.h
    ${SRC_DIR}/lookup/loader/*.cpp
)
list(APPEND LOOKUP_SRC ${LOOKUP_LOADER_SRC})

# Collect sources automatically
file(GLOB SYMM_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/symmetry/*.h
    ${SRC_DIR}/symmetry/*.cpp
)

# Collect sources automatically
file(GLOB BASIS_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/basis/*.h
    ${SRC_DIR}/basis/*.cpp
)

# Collect sources automatically
file(GLOB INT_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/integrals/*.h
    ${SRC_DIR}/integrals/*.cpp
)

# Collect sources automatically
file(GLOB SCF_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/scf/*.h
    ${SRC_DIR}/scf/*.cpp
)

file(GLOB POPULATIONS_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/populations/*.h
    ${SRC_DIR}/populations/*.cpp
)

# Collect sources automatically
file(GLOB POSTHF_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/post_hf/*.h
    ${SRC_DIR}/post_hf/*.cpp
    ${SRC_DIR}/post_hf/cc/*.h
    ${SRC_DIR}/post_hf/cc/*.cpp
    ${SRC_DIR}/post_hf/casscf/*.h
    ${SRC_DIR}/post_hf/casscf/*.cpp
    ${SRC_DIR}/post_hf/ci/*.h
    ${SRC_DIR}/post_hf/ci/*.cpp
    ${SRC_DIR}/post_hf/ri/*.h
    ${SRC_DIR}/post_hf/ri/*.cpp
)
list(REMOVE_ITEM POSTHF_SRC ${SRC_DIR}/post_hf/casscf.cpp)

# planck-dft only needs a subset of post_hf:
#   integrals.cpp        — AO-ERI / AO→MO transforms used for hybrid-XC exact
#                          exchange (dft/driver.cpp) and stability analysis
#                          (scf/stability.cpp)
#   mp2.cpp              — MP2 driver entry points
#   mp2_internal.cpp     — shared ChemistsERIs / frozen-orbital helpers
#   mp2_rmp2.cpp         — RMP2 kernel + RDM builders
#   mp2_ump2.cpp         — UMP2 kernel + RDM builders
#   mp2_gradient.cpp     — RMP2/UMP2 gradient intermediates, referenced from
#                          gradient/gradient.cpp
#   rhf_response.cpp     — solve_rhf_cphf, used by mp2_gradient.cpp
#   casscf/orbital.cpp, casscf/aug-hessian.cpp,
#   casscf/aug-hessian-orbital.cpp — apply_orbital_rotation /
#                          solve_augmented_hessian, called unconditionally
#                          from run_rhf's/run_uhf's SOSCF branch (scf/scf.cpp,
#                          which planck-dft links for its shared SAD/DIIS
#                          helpers even though it never calls run_rhf/run_uhf
#                          itself). Their own includes are limited to
#                          integrals/os.h, post_hf/integrals.h, and
#                          post_hf/ri/ri_eri.h, all already listed above, so
#                          this pulls in no other CASSCF machinery.
# The rest of CASSCF, RASSCF, and coupled-cluster sources are intentionally
# still excluded.
set(POSTHF_DFT_SRC
    ${SRC_DIR}/post_hf/integrals.h
    ${SRC_DIR}/post_hf/integrals.cpp
    ${SRC_DIR}/post_hf/mp2.h
    ${SRC_DIR}/post_hf/mp2.cpp
    ${SRC_DIR}/post_hf/mp2_t2_storage.cpp
    ${SRC_DIR}/post_hf/mp2_internal.h
    ${SRC_DIR}/post_hf/mp2_internal.cpp
    ${SRC_DIR}/post_hf/mp2_rmp2.cpp
    ${SRC_DIR}/post_hf/mp2_ump2.cpp
    ${SRC_DIR}/post_hf/mp2_gradient.h
    ${SRC_DIR}/post_hf/mp2_gradient.cpp
    ${SRC_DIR}/post_hf/ri/ri_eri.h
    ${SRC_DIR}/post_hf/ri/ri_eri.cpp
    ${SRC_DIR}/post_hf/cc/diis.h
    ${SRC_DIR}/post_hf/cc/diis.cpp
    ${SRC_DIR}/post_hf/rhf_response.h
    ${SRC_DIR}/post_hf/rhf_response.cpp
    ${SRC_DIR}/post_hf/uhf_response.h
    ${SRC_DIR}/post_hf/uhf_response.cpp
    ${SRC_DIR}/post_hf/orbital_hessian.h
    ${SRC_DIR}/post_hf/orbital_hessian.cpp
    ${SRC_DIR}/post_hf/casscf/orbital.h
    ${SRC_DIR}/post_hf/casscf/orbital.cpp
    ${SRC_DIR}/post_hf/casscf/aug-hessian.h
    ${SRC_DIR}/post_hf/casscf/aug-hessian.cpp
    ${SRC_DIR}/post_hf/casscf/aug-hessian-orbital.h
    ${SRC_DIR}/post_hf/casscf/aug-hessian-orbital.cpp
)

file(GLOB GRADIENT_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/gradient/*.h
    ${SRC_DIR}/gradient/*.cpp
)

file(GLOB OPT_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/opt/*.h
    ${SRC_DIR}/opt/*.cpp
)

file(GLOB FREQ_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/freq/*.h
    ${SRC_DIR}/freq/*.cpp
)

file(GLOB SOLVATION_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/solvation/*.h
    ${SRC_DIR}/solvation/*.cpp
)

file(GLOB BSSE_SRC CONFIGURE_DEPENDS
    ${SRC_DIR}/bsse/*.h
    ${SRC_DIR}/bsse/*.cpp
)

# The HF workflow (HartreeFock::Driver::run) is shared by every front end;
# each front end supplies its own thin main().
set(HF_DRIVER_SRC
    ${SRC_DIR}/hf_driver.cpp
)
set(HF_MAIN_SRC
    ${SRC_DIR}/driver.cpp
    ${HF_DRIVER_SRC}
)

# DFT compute/CLI sources without the entry point, so multiple front ends
# (planck-dft, planck-mpi) can share the DFT driver.
set(DFT_LIB_SRC
    ${SRC_DIR}/dft/analytic_hessian.cpp
    ${SRC_DIR}/dft/analytic_hessian.h
    ${SRC_DIR}/dft/ao_grid.h
    ${SRC_DIR}/dft/dft_gradient.cpp
    ${SRC_DIR}/dft/dft_gradient.h
    ${SRC_DIR}/dft/dh_pt2_gradient.cpp
    ${SRC_DIR}/dft/dh_pt2_gradient.h
    ${SRC_DIR}/dft/dispersion.cpp
    ${SRC_DIR}/dft/dispersion.h
    ${SRC_DIR}/dft/udh_ks_response.cpp
    ${SRC_DIR}/dft/udh_ks_response.h
    ${SRC_DIR}/dft/udh_driver.cpp
    ${SRC_DIR}/dft/udh_pt2_gradient.cpp
    ${SRC_DIR}/dft/udh_pt2_orbital.cpp
    ${SRC_DIR}/dft/udh_zvector.cpp
    ${SRC_DIR}/dft/udh_relaxed_density.cpp
    ${SRC_DIR}/dft/udh_overlap_density.cpp
    ${SRC_DIR}/dft/udh_two_particle_density.cpp
    ${SRC_DIR}/dft/udh_xc_ii.cpp
    ${SRC_DIR}/dft/udh_xc_ii_gga.cpp
    ${SRC_DIR}/dft/driver.cpp
    ${SRC_DIR}/dft/driver.h
    ${SRC_DIR}/dft/ks_matrix.cpp
    ${SRC_DIR}/dft/ks_matrix.h
    ${SRC_DIR}/dft/ks_orbital_hessian.cpp
    ${SRC_DIR}/dft/ks_orbital_hessian.h
    ${SRC_DIR}/dft/uks_level_shift.cpp
    ${SRC_DIR}/dft/uks_level_shift.h
    ${SRC_DIR}/dft/response_packing.cpp
    ${SRC_DIR}/dft/response_packing.h
    ${SRC_DIR}/dft/xc_grid.cpp
    ${SRC_DIR}/dft/xc_grid.h
    ${SRC_DIR}/dft/base/angular.h
    ${SRC_DIR}/dft/base/radial.h
    ${SRC_DIR}/dft/base/grid.h
    ${SRC_DIR}/dft/base/wrapper.h
)
set(DFT_SRC
    ${SRC_DIR}/dft/main.cpp
    ${DFT_LIB_SRC}
)

# Executable target
add_executable(hartree-fock
    ${BASE_SRC}
    ${HF_MAIN_SRC}
    ${LOOKUP_SRC}
    ${SYMM_SRC}
    ${BASIS_SRC}
    ${INT_SRC}
    ${IO_SRC}
    ${SCF_SRC}
    ${SOLVATION_SRC}
    ${BSSE_SRC}
    ${POPULATIONS_SRC}
    ${POSTHF_SRC}
    ${GRADIENT_SRC}
    ${OPT_SRC}
    ${FREQ_SRC}
)

target_include_directories(hartree-fock PUBLIC
    ${SRC_DIR}
    ${CMAKE_BINARY_DIR}
    ${MSYM_INSTALL_DIR}/include
    ${eigen_SOURCE_DIR}
)

target_link_libraries(hartree-fock
    ${MSYM_INSTALL_DIR}/lib/libmsym.a
)

add_dependencies(hartree-fock libmsym)

# OpenMP linkage
if(USE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(hartree-fock OpenMP::OpenMP_CXX)
    target_compile_definitions(hartree-fock PRIVATE USE_OPENMP)
endif()
# Normalize the arbitrary-lower-ranks option to a 0/1 macro so the registry can
# guard its #include of the companion TU on it.
if(PLANCK_CC_ARBITRARY_LOWER_RANKS)
    set(_planck_cc_arb_lower 1)
else()
    set(_planck_cc_arb_lower 0)
endif()
# Reaches choose_rccsdt_backend: a dressed build must select the TensorOptimized backend,
# since that is the only one that runs the ccgen-generated triples kernel dressing rewrites.
if(PLANCK_CC_DRESS_OPERATORS)
    set(_planck_cc_dressed 1)
else()
    set(_planck_cc_dressed 0)
endif()
if(PLANCK_CC_UCC)
    set(_planck_cc_ucc 1)
else()
    set(_planck_cc_ucc 0)
endif()
# The CC feature set of the post-HF driver. hartree-fock and planck-mpi run the
# same driver, so both take this one list; planck-mpi once lacked the UCC and
# dressing entries and so had no uccsd(t) (docs/CC_MPI_SCOPE.md).
set(_planck_posthf_cc_defs
    PLANCK_CC_MAXORDER=${PLANCK_CC_MAXORDER}
    PLANCK_CC_ARBITRARY_LOWER_RANKS=${_planck_cc_arb_lower}
    PLANCK_CC_DRESS_OPERATORS=${_planck_cc_dressed}
    PLANCK_CC_UCC=${_planck_cc_ucc})
target_compile_definitions(hartree-fock PRIVATE ${_planck_posthf_cc_defs})

add_executable(planck-dft
    ${BASE_SRC}
    ${DFT_SRC}
    ${LOOKUP_SRC}
    ${SYMM_SRC}
    ${BASIS_SRC}
    ${INT_SRC}
    ${IO_SRC}
    ${SCF_SRC}
    ${SOLVATION_SRC}
    ${BSSE_SRC}
    ${POPULATIONS_SRC}
    ${POSTHF_DFT_SRC}
    ${GRADIENT_SRC}
    ${OPT_SRC}
    ${FREQ_SRC}
)

# Generated CC TUs are compiled in shards into planck_cc_generated (below):
# <stem>.h plus <stem>_s0.cpp ... _s<N-1>.cpp (python/ccgen/emit/shard.py).
# One compile holding every kernel needed > 8 GiB at rank 4 with UCC (76 MB of
# source). N per (rank, kind) keeps a shard near 1.4 MB, measured at rank 4:
# T 3.7 MB, UCC T 2.1 MB, Λ 21.9 MB, UCC Λ 42.5 MB. Peak compile memory at -O1
# is 1.31 GB for a 1.4 MB shard and 1.74 GB for 2.8 MB (headers alone 0.35 GB;
# GCC's ggc params do not lower it), so -j4 stays near 5 GB. The generator
# warns when a shard passes 4 MB.
# ponytail: ranks 5-6 are unmeasured guesses; raise them when the warning fires.
function(_planck_cc_shards method kind out)
    list(FIND _planck_cc_method_by_rank ${method} _idx)
    math(EXPR _rank "${_idx} + 2")
    set(_n 1)
    if(_rank EQUAL 3)
        set(_counts T 1 T_UCC 1 L 1 L_UCC 2 D 1)   # UCC Λ-CCSDT is 3.3 MB
    elseif(_rank EQUAL 4)
        set(_counts T 3 T_UCC 2 L 16 L_UCC 32 D 1)   # density: 0.3 MB, all ranks
    elseif(_rank GREATER 4)
        set(_counts T 12 T_UCC 8 L 64 L_UCC 128 D 4)
    endif()
    if(_rank GREATER_EQUAL 3)
        list(FIND _counts ${kind} _k)
        math(EXPR _k "${_k} + 1")
        list(GET _counts ${_k} _n)
    endif()
    set(${out} ${_n} PARENT_SCOPE)
endfunction()

# Append <stem>.h and its shard sources to OUT_FILES and the .cpp to the
# library sources, and `METHOD=N` to OUT_ARGS (the generator's --shards).
function(_planck_cc_tu stem method kind out_files out_args)
    _planck_cc_shards(${method} ${kind} _n)
    set(_files ${${out_files}} ${CMAKE_BINARY_DIR}/generated/cc/${stem}.h)
    math(EXPR _last "${_n} - 1")
    foreach(_k RANGE 0 ${_last})
        list(APPEND _files ${CMAKE_BINARY_DIR}/generated/cc/${stem}_s${_k}.cpp)
        list(APPEND _planck_cc_generated_sources
            ${CMAKE_BINARY_DIR}/generated/cc/${stem}_s${_k}.cpp)
    endforeach()
    set(${out_files} ${_files} PARENT_SCOPE)
    set(${out_args} ${${out_args}} ${method}=${_n} PARENT_SCOPE)
    set(_planck_cc_generated_sources ${_planck_cc_generated_sources} PARENT_SCOPE)
endfunction()

set(_planck_cc_generated_sources "")
if(Python3_Interpreter_FOUND)
    # RCC methods to emit. The plain <method>_planck_generated.cpp TU is consumed
    # only at rank >= 4 (generated_kernel_registry.cpp); rank 3 runs through its
    # arbitrary-order companion, emitted only with PLANCK_CC_ARBITRARY_LOWER_RANKS.
    # Rank 2 (ccsd) has its own invocation below, in every build.
    # ponytail: the script still writes the unused plain ccsdt TU as a side
    # effect; add a generator flag if that generation time ever matters.
    set(_ccgen_rcc_methods "")
    foreach(_planck_cc_method ${PLANCK_CC_METHODS})
        list(FIND _planck_cc_method_by_rank ${_planck_cc_method} _planck_cc_method_rank_idx)
        if(_planck_cc_method_rank_idx GREATER_EQUAL 2 OR
           (_planck_cc_method_rank_idx EQUAL 1 AND PLANCK_CC_ARBITRARY_LOWER_RANKS))
            list(APPEND _ccgen_rcc_methods ${_planck_cc_method})
        endif()
    endforeach()

    set(_ccgen_planck_kernel_args
        --output-dir ${CMAKE_BINARY_DIR}/generated/cc
        --methods ${_ccgen_rcc_methods}
        --engine ${PLANCK_CC_ENGINE}
        --intermediate-threshold ${PLANCK_CC_INTERMEDIATE_THRESHOLD}
    )
    if(PLANCK_CC_INCLUDE_INTERMEDIATES)
        list(APPEND _ccgen_planck_kernel_args --include-intermediates)
    endif()
    if(PLANCK_CC_ARBITRARY_LOWER_RANKS)
        list(APPEND _ccgen_planck_kernel_args --arbitrary-lower-ranks)
    endif()

    # Rank 2: the spatial RCCSD behind `ccsd(t)` (docs/CCSD_T_SIZE_SCOPE.md).
    # Emitted in every build and always dressed (derived), whatever
    # PLANCK_CC_DRESS_OPERATORS says: undressed it is ~85x slower (C1 H2O2/6-31G
    # 45.5 s against 0.54 s) and slower than the hand-written RCCSD it replaced.
    set(_ccgen_rank2_kernel_args
        --output-dir ${CMAKE_BINARY_DIR}/generated/cc
        --methods ccsd
        --engine ${PLANCK_CC_ENGINE}
        --arbitrary-lower-ranks
        --dressing derived
    )
    if(PLANCK_CC_SPIN_ADAPT)
        list(APPEND _ccgen_planck_kernel_args --spin-adapt)
        list(APPEND _ccgen_rank2_kernel_args --spin-adapt)
    endif()
    # W3.1: the emitter now takes one dressing axis with a value. The option name
    # stays PLANCK_CC_DRESS_OPERATORS (an existing, documented switch), but the
    # flag it passes is the current spelling -- `--dress-operators` still works as
    # a deprecated alias, and passing it here would print that warning on every
    # configure. `derived` (the factorizer route) is not selectable yet; it is
    # refused by the emitter until W3.2 wires it.
    if(PLANCK_CC_DRESS_OPERATORS)
        list(APPEND _ccgen_planck_kernel_args --dressing ${PLANCK_CC_DRESSING})
    endif()

    # The UCC emit is a SECOND invocation, not a flag on the first: --ucc and
    # --spin-adapt are mutually exclusive (they resolve spin in opposite
    # directions), and the RCC translation units must still be emitted either way.
    set(_ccgen_ucc_kernel_args
        --output-dir ${CMAKE_BINARY_DIR}/generated/cc
        --methods ${PLANCK_CC_METHODS}
        --engine ${PLANCK_CC_ENGINE}
        --ucc
    )
    # Same dressing axis as the RCC emit: the derived route factorizes whatever
    # manifold reaches it, spin-resolved UCC terms included.
    if(PLANCK_CC_DRESS_OPERATORS)
        list(APPEND _ccgen_ucc_kernel_args --dressing ${PLANCK_CC_DRESSING})
    endif()

    # Every ccgen python source the generator can reach, so an edit anywhere in
    # the package invalidates the generated TUs. CONFIGURE_DEPENDS matches the
    # pattern already used for the C++ source globs below: a file added or removed
    # is picked up on the next configure without hand-maintaining this list.
    file(GLOB_RECURSE _ccgen_package_sources CONFIGURE_DEPENDS
        ${CMAKE_SOURCE_DIR}/python/ccgen/*.py)

    # Custom commands do not see cache variables, so the collapse depth reaches
    # their DEPENDS through a stamp rewritten only when its value changes.
    set(_ccgen_omp_stamp ${CMAKE_BINARY_DIR}/generated/cc/omp_collapse.stamp)
    set(_ccgen_omp_value "${PLANCK_CC_OMP_COLLAPSE}\n")
    set(_ccgen_omp_old "")
    if(EXISTS ${_ccgen_omp_stamp})
        file(READ ${_ccgen_omp_stamp} _ccgen_omp_old)
    endif()
    if(NOT _ccgen_omp_old STREQUAL _ccgen_omp_value)
        file(WRITE ${_ccgen_omp_stamp} "${_ccgen_omp_value}")
    endif()
    set(_ccgen_env ${CMAKE_COMMAND} -E env CCGEN_OMP_COLLAPSE=${PLANCK_CC_OMP_COLLAPSE})

    # Compute the exact output file list ccgen writes, mirroring
    # generate_planck_cc_kernels.py's naming rule, so OUTPUT can be declared and
    # the custom command only reruns when something upstream actually changed.
    # This is what fixes the every-build regeneration: add_custom_target has no
    # OUTPUT, so CMake reran the generator (and every C++ TU it touches, up to
    # 20+ MB of it) unconditionally, even though the emitted content is
    # deterministic and was almost always unchanged.
    set(_ccgen_planck_outputs "")
    set(_ccgen_planck_shards "")
    set(_ccgen_ucc_outputs "")
    set(_ccgen_ucc_shards "")
    foreach(_planck_cc_method ${PLANCK_CC_METHODS})
        if(PLANCK_CC_UCC)
            _planck_cc_tu(${_planck_cc_method}_ucc_planck_generated ${_planck_cc_method}
                          T_UCC _ccgen_ucc_outputs _ccgen_ucc_shards)
        endif()
        list(FIND _planck_cc_method_by_rank ${_planck_cc_method} _planck_cc_method_rank_idx)
        if(_planck_cc_method_rank_idx GREATER_EQUAL 2)
            _planck_cc_tu(${_planck_cc_method}_planck_generated ${_planck_cc_method}
                          T _ccgen_planck_outputs _ccgen_planck_shards)
        elseif(_planck_cc_method_rank_idx EQUAL 1 AND PLANCK_CC_ARBITRARY_LOWER_RANKS)
            # Rank-3 arbitrary-order companion, RCC side only -- the UCC
            # invocation never passes --arbitrary-lower-ranks, so it emits none.
            _planck_cc_tu(${_planck_cc_method}_arbitrary_planck_generated ${_planck_cc_method}
                          T _ccgen_planck_outputs _ccgen_planck_shards)
        endif()
    endforeach()

    if(_ccgen_rcc_methods)
    add_custom_command(
        OUTPUT ${_ccgen_planck_outputs}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/generated/cc
        COMMAND ${_ccgen_env} ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                ${_ccgen_planck_kernel_args} --shards ${_ccgen_planck_shards}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/python
        DEPENDS
            ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
            ${_ccgen_package_sources}
            ${_ccgen_omp_stamp}
        COMMENT "Generating Planck-compatible CC kernels with ccgen (up to rank ${PLANCK_CC_MAXORDER}: ${_ccgen_rcc_methods})"
    )
    endif()

    # CCSD(T) W/V builders (docs/CCSD_T_SCOPE.md). Generated in every build,
    # whatever PLANCK_CC_MAXORDER is: (T) reads only t1/t2. Included by
    # src/post_hf/cc/ccsd_t.cpp, which reports (T) unavailable without it.
    set(_ccgen_ccsd_t_output ${CMAKE_BINARY_DIR}/generated/cc/ccsd_t_planck_generated.cpp)
    add_custom_command(
        OUTPUT ${_ccgen_ccsd_t_output}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/generated/cc
        COMMAND ${_ccgen_env} ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                --output-dir ${CMAKE_BINARY_DIR}/generated/cc --ccsd-t
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/python
        DEPENDS
            ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
            ${_ccgen_package_sources}
            ${_ccgen_omp_stamp}
        COMMENT "Generating CCSD(T) kernels with ccgen")

    set(_ccgen_rank2_output "")
    set(_ccgen_rank2_shards "")
    _planck_cc_tu(ccsd_arbitrary_planck_generated ccsd T _ccgen_rank2_output _ccgen_rank2_shards)
    add_custom_command(
        OUTPUT ${_ccgen_rank2_output}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/generated/cc
        COMMAND ${_ccgen_env} ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                ${_ccgen_rank2_kernel_args} --shards ${_ccgen_rank2_shards}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/python
        DEPENDS
            ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
            ${_ccgen_package_sources}
            ${_ccgen_omp_stamp}
        COMMENT "Generating the dressed rank-2 RCCSD kernel with ccgen")

    # Λ residual kernels (docs/CC_LAMBDA_SCOPE.md, 3b), for the RCC ranks
    # this build runs generated (rank 2 always, rank 3 with
    # PLANCK_CC_ARBITRARY_LOWER_RANKS, ranks >= 4 by PLANCK_CC_MAXORDER).
    # Always spin-adapted and dressed (derived), like the rank-2 T kernels:
    # the emitter has no spin-orbital or `recognized` Λ route.
    set(_ccgen_lambda_methods ccsd ${_ccgen_rcc_methods})
    set(_ccgen_lambda_outputs "")
    set(_ccgen_lambda_shards "")
    foreach(_m ${_ccgen_lambda_methods})
        _planck_cc_tu(${_m}_lambda_planck_generated ${_m} L _ccgen_lambda_outputs _ccgen_lambda_shards)
    endforeach()
    add_custom_command(
        OUTPUT ${_ccgen_lambda_outputs}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/generated/cc
        COMMAND ${_ccgen_env} ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                --output-dir ${CMAKE_BINARY_DIR}/generated/cc
                --methods ${_ccgen_lambda_methods}
                --engine ${PLANCK_CC_ENGINE}
                --spin-adapt --dressing derived --lambda
                --shards ${_ccgen_lambda_shards}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/python
        DEPENDS
            ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
            ${_ccgen_package_sources}
            ${_ccgen_omp_stamp}
        COMMENT "Generating the Λ residual kernels with ccgen (${_ccgen_lambda_methods})")

    # Unrelaxed 1-RDM density kernels (docs/CC_LAMBDA_SCOPE.md, 3d), for the
    # same RCC ranks as the Λ kernels.
    set(_ccgen_density_outputs "")
    set(_ccgen_density_shards "")
    foreach(_m ${_ccgen_lambda_methods})
        _planck_cc_tu(${_m}_density_planck_generated ${_m} D _ccgen_density_outputs _ccgen_density_shards)
    endforeach()
    add_custom_command(
        OUTPUT ${_ccgen_density_outputs}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/generated/cc
        COMMAND ${_ccgen_env} ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                --output-dir ${CMAKE_BINARY_DIR}/generated/cc
                --methods ${_ccgen_lambda_methods}
                --engine ${PLANCK_CC_ENGINE}
                --spin-adapt --dressing derived --density
                --shards ${_ccgen_density_shards}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/python
        DEPENDS
            ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
            ${_ccgen_package_sources}
            ${_ccgen_omp_stamp}
        COMMENT "Generating the CC density kernels with ccgen (${_ccgen_lambda_methods})")

    add_custom_target(ccgen-planck-kernels
        DEPENDS ${_ccgen_planck_outputs} ${_ccgen_ccsd_t_output} ${_ccgen_rank2_output}
                ${_ccgen_lambda_outputs} ${_ccgen_density_outputs})

    # The UCC emit is a separate add_custom_command with its own OUTPUT, not a
    # POST_BUILD step on the target above: POST_BUILD commands are tied to
    # whether the TARGET reran, and a target with declared OUTPUT only reruns
    # when ITS OUTPUT is stale -- which says nothing about whether the UCC
    # OUTPUT files are present or current. Two independent commands, each with
    # its own OUTPUT, is what makes both halves independently skippable.
    if(PLANCK_CC_UCC)
        add_custom_command(
            OUTPUT ${_ccgen_ucc_outputs}
            COMMAND ${_ccgen_env} ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                    ${_ccgen_ucc_kernel_args} --shards ${_ccgen_ucc_shards}
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/python
            DEPENDS
                ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                ${_ccgen_package_sources}
                ${_ccgen_omp_stamp}
            COMMENT "Generating unrestricted (UCC) CC kernels with ccgen")

        # The UCC Λ kernels, one per UCC method (docs/CC_LAMBDA_SCOPE.md, 3b).
        set(_ccgen_ucc_lambda_outputs "")
        set(_ccgen_ucc_lambda_shards "")
        foreach(_m ${PLANCK_CC_METHODS})
            _planck_cc_tu(${_m}_ucc_lambda_planck_generated ${_m} L_UCC
                          _ccgen_ucc_lambda_outputs _ccgen_ucc_lambda_shards)
        endforeach()
        add_custom_command(
            OUTPUT ${_ccgen_ucc_lambda_outputs}
            COMMAND ${_ccgen_env} ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                    --output-dir ${CMAKE_BINARY_DIR}/generated/cc
                    --methods ${PLANCK_CC_METHODS}
                    --engine ${PLANCK_CC_ENGINE}
                    --ucc --dressing derived --lambda
                    --shards ${_ccgen_ucc_lambda_shards}
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/python
            DEPENDS
                ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                ${_ccgen_package_sources}
                ${_ccgen_omp_stamp}
            COMMENT "Generating the UCC Λ residual kernels with ccgen")

        set(_ccgen_ucc_density_outputs "")
        set(_ccgen_ucc_density_shards "")
        foreach(_m ${PLANCK_CC_METHODS})
            _planck_cc_tu(${_m}_ucc_density_planck_generated ${_m} D
                          _ccgen_ucc_density_outputs _ccgen_ucc_density_shards)
        endforeach()
        add_custom_command(
            OUTPUT ${_ccgen_ucc_density_outputs}
            COMMAND ${_ccgen_env} ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                    --output-dir ${CMAKE_BINARY_DIR}/generated/cc
                    --methods ${PLANCK_CC_METHODS}
                    --engine ${PLANCK_CC_ENGINE}
                    --ucc --dressing derived --density
                    --shards ${_ccgen_ucc_density_shards}
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/python
            DEPENDS
                ${CMAKE_SOURCE_DIR}/python/generate_planck_cc_kernels.py
                ${_ccgen_package_sources}
                ${_ccgen_omp_stamp}
            COMMENT "Generating the UCC density kernels with ccgen")

        add_custom_target(ccgen-planck-ucc-kernels
            DEPENDS ${_ccgen_ucc_outputs} ${_ccgen_ucc_lambda_outputs}
                    ${_ccgen_ucc_density_outputs})
        add_dependencies(ccgen-planck-kernels ccgen-planck-ucc-kernels)
    endif()

    message(STATUS "ccgen     : emitting Planck CC kernels up to rank ${PLANCK_CC_MAXORDER} [${PLANCK_CC_METHODS}] via ${PLANCK_CC_ENGINE} engine")
endif()

if(Python3_Interpreter_FOUND)
    add_dependencies(hartree-fock ccgen-planck-kernels)

    # The generated CC kernels, compiled once for every binary that runs them,
    # one shard per TU. -O1: the residual kernels are long straight-line
    # functions on which -O3 is super-linear in compile time and gains little
    # (docs/CCGEN_GENERATED_CC_COST.md).
    add_library(planck_cc_generated STATIC ${_planck_cc_generated_sources})
    add_dependencies(planck_cc_generated ccgen-planck-kernels)
    target_compile_options(planck_cc_generated PRIVATE -O1)
    target_include_directories(planck_cc_generated PRIVATE
        ${SRC_DIR} ${CMAKE_BINARY_DIR} ${eigen_SOURCE_DIR})
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck_cc_generated PUBLIC OpenMP::OpenMP_CXX)
    endif()
    target_link_libraries(hartree-fock planck_cc_generated)
endif()

target_include_directories(planck-dft PUBLIC
    ${SRC_DIR}
    ${CMAKE_BINARY_DIR}
    ${MSYM_INSTALL_DIR}/include
    ${LIBXC_INSTALL_DIR}/include
    ${eigen_SOURCE_DIR}
)

target_link_libraries(planck-dft
    ${MSYM_INSTALL_DIR}/lib/libmsym.a
    ${LIBXC_INSTALL_DIR}/lib/libxc.a
)

add_dependencies(planck-dft libmsym libxc)
if(Python3_Interpreter_FOUND)
    add_dependencies(planck-dft ccgen-planck-kernels)
endif()
target_compile_definitions(planck-dft PRIVATE USING_Libxc PLANCK_CC_MAXORDER=${PLANCK_CC_MAXORDER} PLANCK_CC_ARBITRARY_LOWER_RANKS=${_planck_cc_arb_lower} PLANCK_CC_DRESS_OPERATORS=${_planck_cc_dressed})

if(USE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(planck-dft OpenMP::OpenMP_CXX)
    target_compile_definitions(planck-dft PRIVATE USE_OPENMP)
endif()

# Install executable
install(TARGETS hartree-fock DESTINATION bin)
# libecpint is linked statically, so its MIT notice ships with the binaries.
install(FILES "${LIBECPINT_SOURCE_DIR}/LICENSE"
        DESTINATION share/doc/planck RENAME libecpint-LICENSE COMPONENT RuntimeData)
install(TARGETS planck-dft DESTINATION bin)

# ── planck-mpi: unified hybrid MPI/OpenMP front end (opt-in) ───────────────────
# One binary that dispatches HF vs DFT on calculator.is_dft_run(). Built when
# BUILD_MPI=ON. If MPI is found it links MPI and defines USE_MPI; otherwise it
# still builds as a plain serial binary so the dispatch logic is testable without
# an MPI toolchain (single rank 0). See docs/HPC_MPI.md.
option(BUILD_MPI "Build the unified planck-mpi front end" OFF)
if(BUILD_MPI)
    add_executable(planck-mpi
        ${SRC_DIR}/mpi/main.cpp
        ${HF_DRIVER_SRC}
        ${DFT_LIB_SRC}
        ${BASE_SRC}
        ${LOOKUP_SRC}
        ${SYMM_SRC}
        ${BASIS_SRC}
        ${INT_SRC}
        ${IO_SRC}
        ${SCF_SRC}
        ${SOLVATION_SRC}
        ${BSSE_SRC}
        ${POPULATIONS_SRC}
        ${POSTHF_SRC}
        ${GRADIENT_SRC}
        ${OPT_SRC}
        ${FREQ_SRC}
    )

    target_include_directories(planck-mpi PUBLIC
        ${SRC_DIR}
        ${CMAKE_BINARY_DIR}
        ${MSYM_INSTALL_DIR}/include
        ${LIBXC_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_link_libraries(planck-mpi
        ${MSYM_INSTALL_DIR}/lib/libmsym.a
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-mpi libmsym libxc)
    if(Python3_Interpreter_FOUND)
        add_dependencies(planck-mpi ccgen-planck-kernels)
        target_link_libraries(planck-mpi planck_cc_generated)
    endif()
    # USING_Libxc enables the libxc-backed XC path (same as planck-dft).
    target_compile_definitions(planck-mpi PRIVATE USING_Libxc ${_planck_posthf_cc_defs})

    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-mpi OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-mpi PRIVATE USE_OPENMP)
    endif()

    find_package(MPI QUIET)
    if(MPI_CXX_FOUND)
        target_link_libraries(planck-mpi MPI::MPI_CXX)
        target_compile_definitions(planck-mpi PRIVATE USE_MPI)
        message(STATUS "planck-mpi : MPI found — hybrid MPI/OpenMP build")
    else()
        message(STATUS "planck-mpi : MPI not found — serial dispatch build (single rank)")
    endif()

    install(TARGETS planck-mpi DESTINATION bin)
endif()

# ── Optional utility tools ────────────────────────────────────────────────────
option(BUILD_TOOLS "Build utility tools (chkdump checkpoint formatter)" ON)

if(BUILD_TOOLS)
    add_executable(chkdump
        ${CMAKE_SOURCE_DIR}/tools/chkdump.cpp
    )

    target_include_directories(chkdump PRIVATE
        ${eigen_SOURCE_DIR}
    )

    set_target_properties(chkdump PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    install(TARGETS chkdump DESTINATION bin)

    message(STATUS "Tools : chkdump enabled")
else()
    message(STATUS "Tools : disabled (BUILD_TOOLS=OFF)")
endif()

find_package(Python3 COMPONENTS Interpreter)

if(BUILD_TESTING)
    # Release adds -DNDEBUG, which compiles every assert() in a test out and
    # lets it pass vacuously. Keep asserts live in the test sources only; the
    # production sources linked into the test binaries are unchanged.
    file(GLOB _planck_test_sources CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/*.cpp)
    set_source_files_properties(${_planck_test_sources} PROPERTIES COMPILE_OPTIONS -UNDEBUG)

    # Test-only front end of the same driver, with a typed UDH validation
    # ledger. Not installed; normal CLI/MPI guards remain unchanged.
    add_executable(planck-udh-validation
        ${CMAKE_SOURCE_DIR}/tests/udh_gradient_main.cpp
        ${BASE_SRC} ${DFT_LIB_SRC} ${LOOKUP_SRC} ${SYMM_SRC} ${BASIS_SRC}
        ${INT_SRC} ${IO_SRC} ${SCF_SRC} ${SOLVATION_SRC} ${POPULATIONS_SRC}
        ${POSTHF_DFT_SRC} ${GRADIENT_SRC} ${OPT_SRC} ${FREQ_SRC} ${BSSE_SRC})
    target_include_directories(planck-udh-validation PRIVATE ${SRC_DIR} ${CMAKE_BINARY_DIR}
        ${MSYM_INSTALL_DIR}/include ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-udh-validation ${MSYM_INSTALL_DIR}/lib/libmsym.a ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-udh-validation libmsym libxc)
    target_compile_definitions(planck-udh-validation PRIVATE USING_Libxc PLANCK_CC_MAXORDER=${PLANCK_CC_MAXORDER}
        PLANCK_CC_ARBITRARY_LOWER_RANKS=${_planck_cc_arb_lower} PLANCK_CC_DRESS_OPERATORS=${_planck_cc_dressed})
    if(Python3_Interpreter_FOUND)
        add_dependencies(planck-udh-validation ccgen-planck-kernels)
        add_test(NAME planck-udh-molecular-runner
            COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_molecular_audit.py -v)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-udh-validation OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-udh-validation PRIVATE USE_OPENMP)
    endif()

    if(Python3_Interpreter_FOUND)
        add_test(NAME planck-dh-workflow-runner
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_dh_workflow_audit.py -v)
        add_test(NAME planck-dh-grid-sigma-hoist
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_dh_grid_sigma_hoist.py -v)
        add_test(NAME planck-dh-o3-zvector-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_dh_o3_zvector.py -v)
    endif()
    add_executable(planck-uks-level-shift
        ${CMAKE_SOURCE_DIR}/tests/uks_level_shift.cpp
        ${SRC_DIR}/dft/uks_level_shift.cpp
    )
    target_include_directories(planck-uks-level-shift PRIVATE ${SRC_DIR} ${eigen_SOURCE_DIR})
    add_test(NAME planck-uks-level-shift COMMAND planck-uks-level-shift)

    # R0: exact-exchange B-block indexing shared by the RKS and UKS Casida
    # builders.  Header-only by design: the test checks the production helper
    # without linking the entire DFT driver.
    add_executable(planck-tddft-exchange
        ${CMAKE_SOURCE_DIR}/tests/tddft_exchange.cpp
    )
    target_include_directories(planck-tddft-exchange PRIVATE ${SRC_DIR} ${eigen_SOURCE_DIR})
    add_test(NAME planck-tddft-exchange COMMAND planck-tddft-exchange)

    # Detached UKS DH U0 contract only; no production workflow enablement.
    add_executable(planck-udh-pt2-energy-contract
        ${CMAKE_SOURCE_DIR}/tests/udh_pt2_energy_contract.cpp
        ${SRC_DIR}/dft/udh_pt2_gradient.cpp
    )
    target_include_directories(planck-udh-pt2-energy-contract PRIVATE
        ${SRC_DIR} ${eigen_SOURCE_DIR}
    )
    add_test(NAME planck-udh-pt2-energy-contract COMMAND planck-udh-pt2-energy-contract)
    # U1 detached off-shell stationary functional; no UKS gradient enablement.
    add_executable(planck-udh-pt2-stationary
        ${CMAKE_SOURCE_DIR}/tests/udh_pt2_stationary.cpp
        ${SRC_DIR}/dft/udh_pt2_gradient.cpp
    )
    target_include_directories(planck-udh-pt2-stationary PRIVATE ${SRC_DIR} ${eigen_SOURCE_DIR})
    add_test(NAME planck-udh-pt2-stationary COMMAND planck-udh-pt2-stationary)
    if(Python3_Interpreter_FOUND)
        add_test(NAME planck-dh-o5-backtransform-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_dh_o5_backtransform.py -v)
        add_test(NAME planck-udh-u0-fixtures
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_u0_fixtures.py -v)
        add_test(NAME planck-udh-u1-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_pt2_stationary_contract.py -v)
        add_test(NAME planck-udh-u2-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_ks_response_contract.py -v)
        add_test(NAME planck-udh-u3-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_pt2_orbital_contract.py -v)
        add_test(NAME planck-udh-u4-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_zvector_contract.py -v)
        add_test(NAME planck-udh-u5-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_relaxed_density_contract.py -v)
        add_test(NAME planck-udh-u6-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_overlap_density_contract.py -v)
        add_test(NAME planck-udh-u7-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_two_particle_density_contract.py -v)
        add_test(NAME planck-udh-u8a-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_xc_ii_lda_contract.py -v)
        add_test(NAME planck-udh-u8b-contract
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${CMAKE_SOURCE_DIR}/tests -p test_udh_xc_ii_gga_contract.py -v)
    endif()

    add_executable(planck-dh-pt2-amplitude-density
        ${CMAKE_SOURCE_DIR}/tests/dh_pt2_amplitude_density.cpp
        ${CMAKE_SOURCE_DIR}/tests/dh_o4_contractions.cpp
        ${CMAKE_SOURCE_DIR}/tests/dh_o5_backtransform.cpp
        ${CMAKE_SOURCE_DIR}/tests/dh_grid_sigma.cpp
        ${CMAKE_SOURCE_DIR}/tests/dh_zvector.cpp
        ${SRC_DIR}/post_hf/mp2_t2_storage.cpp
        ${SRC_DIR}/dft/dh_pt2_gradient.cpp
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-dh-pt2-amplitude-density PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR}
    )
    add_executable(planck-casscf-internal
        ${CMAKE_SOURCE_DIR}/tests/casscf_internal.cpp
        ${SRC_DIR}/post_hf/ci/ci.cpp
        ${SRC_DIR}/post_hf/casscf/orbital.cpp
        ${SRC_DIR}/post_hf/ci/rdm.cpp
        ${SRC_DIR}/post_hf/casscf/response.cpp
        ${SRC_DIR}/post_hf/ci/strings.cpp
        ${SRC_DIR}/post_hf/integrals.cpp
        # integrals.cpp now references the RI transform (transform_eri_ri), which
        # lives in ri_eri.cpp — link it plus its rifit/basis deps even though this
        # test only exercises the dense path.
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
        ${SYMM_SRC}
        # SYMM_SRC (mo_symmetry.cpp) now calls BasisFunctions::cart_to_sph_block,
        # defined in src/basis/spherical.cpp — link it (Eigen-only, no msym/xc dep).
        # spherical.cpp in turn delegates L=6 to cart_to_sph_block_recurrence
        # (spherical_recurrence.cpp), so that must be linked too.
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
    )

    add_executable(planck-dft-grid-invariants
        ${CMAKE_SOURCE_DIR}/tests/dft_grid_invariants.cpp
    )

    add_executable(planck-dft-functional-support
        ${CMAKE_SOURCE_DIR}/tests/dft_functional_support.cpp
    )

    # F1 (docs/SOSCF_DFT_ANALYTIC_FXC_SCOPE.md): isolated check that libxc's
    # own analytic second derivative (xc_lda_fxc/xc_gga_fxc) agrees with a
    # finite difference of libxc's own first derivative (vrho/vsigma).
    # Header-only wrapper, so no src/ sources beyond libxc itself.
    add_executable(planck-dft-fxc-selfcheck
        ${CMAKE_SOURCE_DIR}/tests/dft_fxc_selfcheck.cpp
    )

    # S1 (docs/DOUBLE_HYBRID_GRADIENT_KS_VEFF_SCOPE.md, N3.5.7.7): the same
    # idea as the fxc selfcheck one order up -- libxc's analytic third
    # derivative (xc_lda_kxc/xc_gga_kxc) vs a finite difference of its own
    # second derivative. Needed by Eq. 33 Term 1 of the double-hybrid PT2
    # gradient. Header-only wrapper, no src/ sources beyond libxc.
    add_executable(planck-dft-kxc-selfcheck
        ${CMAKE_SOURCE_DIR}/tests/dft_kxc_selfcheck.cpp
    )

    # F3.3 (docs/SOSCF_DFT_ANALYTIC_FXC_SCOPE.md): the GGA analytic
    # Hessian-vector product's T1/T2/T3 terms, verified as isolated
    # point-level checks against libxc's own finite difference. Header-only
    # wrapper, same as the fxc selfcheck above.
    add_executable(planck-dft-gga-hessian-selfcheck
        ${CMAKE_SOURCE_DIR}/tests/dft_gga_hessian_selfcheck.cpp
    )

    # F3.4.1 (docs/SOSCF_DFT_ANALYTIC_FXC_SCOPE.md): confirms the component
    # ORDERING of libxc's polarized-GGA v2rhosigma (6 slots) and v2sigma2 (6
    # slots) arrays by individually finite-differencing each slot -- libxc's
    # header documents component counts but not their order. Header-only
    # wrapper, same as the other fxc selfchecks.
    add_executable(planck-dft-gga-polarized-fxc-ordering
        ${CMAKE_SOURCE_DIR}/tests/dft_gga_polarized_fxc_ordering.cpp
    )

    # F3.4.2 (docs/SOSCF_DFT_ANALYTIC_FXC_SCOPE.md): the polarized-GGA
    # analytic Hessian-vector product's alpha-channel, alpha-only-trial
    # T1+T2+T3+T4 terms, verified as an isolated point-level check against
    # libxc's own finite difference. Header-only wrapper, same as the other
    # fxc selfchecks.
    add_executable(planck-dft-gga-polarized-hessian-selfcheck
        ${CMAKE_SOURCE_DIR}/tests/dft_gga_polarized_hessian_selfcheck.cpp
    )

    # F3.5 (docs/SOSCF_DFT_ANALYTIC_FXC_SCOPE.md): MO projection and (a,i)
    # packing -- verifies pack_hessian_vector_product_cphf_order against an
    # independent hand-computed reference. Needs only response_packing.cpp
    # (Eigen only, no libxc), kept out of driver.cpp specifically so this
    # test does not link the whole KS-loop driver.
    add_executable(planck-dft-hessian-vector-packing
        ${CMAKE_SOURCE_DIR}/tests/dft_hessian_vector_packing.cpp
        ${SRC_DIR}/dft/response_packing.cpp
    )

    # D2.0 (docs/SOSCF_UHF_DFT_SCOPE.md): verifies
    # compute_analytic_xc_hessian_vector_product (the production function
    # promoting F3's point-level algebra) against F3's own formulas, called
    # through the new function's actual signature on a synthetic single-
    # point grid. Needs xc_grid.cpp (density-on-grid evaluator) alongside
    # analytic_hessian.cpp, same as the other DFT grid-consuming tests.
    add_executable(planck-dft-analytic-hessian-production
        ${CMAKE_SOURCE_DIR}/tests/dft_analytic_hessian_production.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
    )

    add_executable(planck-dh-eq41-xc-response
        ${CMAKE_SOURCE_DIR}/tests/dh_eq41_xc_response.cpp
        ${SRC_DIR}/dft/dh_pt2_gradient.cpp
        # dh_pt2_gradient's complete XC-II routines call the AO-center and
        # Becke-partition helpers defined in this translation unit.
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/dft/ks_matrix.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    # D3.0 (docs/SOSCF_UHF_DFT_SCOPE.md): the polarized (UKS) sibling of the
    # above -- verifies compute_analytic_xc_hessian_vector_product_polarized
    # against F3.4's own point-level formulas (check_mixed/check_beta,
    # tests/dft_gga_polarized_hessian_selfcheck.cpp), called through the new
    # function's actual signature on a synthetic single-point grid.
    add_executable(planck-dft-analytic-hessian-polarized-production
        ${CMAKE_SOURCE_DIR}/tests/dft_analytic_hessian_polarized_production.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
    )

    # F2 (docs/SOSCF_DFT_ANALYTIC_FXC_SCOPE.md): confirms the existing
    # density-on-grid evaluator (xc_grid.cpp) is exactly linear in the
    # density matrix, so it needs no changes to serve a Hessian-vector
    # product's response-density input. Needs xc_grid.cpp itself (which
    # transitively pulls in libxc via wrapper.h, same as the fxc selfcheck).
    add_executable(planck-dft-density-response-linearity
        ${CMAKE_SOURCE_DIR}/tests/dft_density_response_linearity.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
    )

    add_executable(planck-eri-derivative-kernels
        ${CMAKE_SOURCE_DIR}/tests/eri_derivative_kernels.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # Keep this unit test independent of polarizability's SCF response dependencies.
    add_executable(planck-multipole-integrals
        ${CMAKE_SOURCE_DIR}/tests/multipole_integrals.cpp
        ${INT_SRC}
        ${SRC_DIR}/populations/multipole.cpp
        ${LOOKUP_SRC}
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
    )

    # Rys rules against independent quadrature moments (n = 1..11, T to 2000).
    add_executable(planck-rys-roots
        ${CMAKE_SOURCE_DIR}/tests/rys_roots.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
    )
    target_include_directories(planck-rys-roots PRIVATE ${SRC_DIR} ${eigen_SOURCE_DIR})

    # boys_vec vs scalar boys bitwise-equality gate.
    add_executable(planck-boys-vec
        ${CMAKE_SOURCE_DIR}/tests/boys_vec.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-boys-vec PRIVATE ${SRC_DIR})

    add_executable(planck-hgp-engine-smoke
        ${CMAKE_SOURCE_DIR}/tests/hgp_engine_smoke.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    # Characterization test for the one-shot full ERI tensor build
    # (ObaraSaika::_compute_2e), ahead of flattening its triangular parallel
    # loop. Pins permutational symmetry + golden checksum/elements.
    add_executable(planck-compute-2e
        ${CMAKE_SOURCE_DIR}/tests/compute_2e_unit.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    # E0 gate for the fused electronic-ESP sweep. Needs only the integral and
    # basis machinery (no SCF, no DFT) -- same source list as
    # planck-fock-accumulate, whose fixture construction this file mirrors,
    # plus the ESP assembly itself.
    add_executable(planck-esp-points
        ${CMAKE_SOURCE_DIR}/tests/esp_points.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/populations/esp.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    add_executable(planck-fock-accumulate
        ${CMAKE_SOURCE_DIR}/tests/fock_accumulate.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/symmetry/integral_symmetry.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    # D2.2.1 (docs/SOSCF_UHF_DFT_SCOPE.md): the Coulomb-response piece of the
    # RKS SOSCF h_op. No new production function -- J is linear in the
    # density, so _compute_2e_j_direct(shell_pairs, dP, ...) (the same
    # memory-direct builder the RKS loop's own per-iteration Coulomb term
    # uses, src/integrals/base.h) IS delta_J(dP). This target only needs the
    # non-DFT integral/basis machinery (no libxc, no grid) -- same source
    # list as planck-fock-accumulate, which this file's fixture construction
    # mirrors. Its Eq. (46) physical-density audit also calls the DH tensor
    # builder, so include its fixed-geometry XC dependencies even though that
    # audit itself uses only direct J/K integrals.
    add_executable(planck-dft-coulomb-response
        ${CMAKE_SOURCE_DIR}/tests/dft_coulomb_response.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/post_hf/mp2_t2_storage.cpp
        ${SRC_DIR}/dft/dh_pt2_gradient.cpp
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    # Detached U2 physical two-spin AO response. No UKS gradient driver.
    add_executable(planck-udh-ks-response
        ${CMAKE_SOURCE_DIR}/tests/udh_ks_response.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/dft/udh_ks_response.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/dft/ks_matrix.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-udh-ks-response PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-udh-ks-response ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-udh-ks-response libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-udh-ks-response OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-udh-ks-response PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-udh-ks-response COMMAND planck-udh-ks-response)

    # U3 detached literal orbital RHS; uses U1 and U2, no UKS driver routing.
    add_executable(planck-udh-pt2-orbital
        ${CMAKE_SOURCE_DIR}/tests/udh_pt2_orbital.cpp
        ${SRC_DIR}/dft/udh_pt2_orbital.cpp
        ${SRC_DIR}/dft/udh_pt2_gradient.cpp
        ${SRC_DIR}/dft/udh_ks_response.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-udh-pt2-orbital PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-udh-pt2-orbital ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-udh-pt2-orbital libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-udh-pt2-orbital OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-udh-pt2-orbital PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-udh-pt2-orbital COMMAND planck-udh-pt2-orbital)

    # U4 detached dense reference solve and co-moving Fock FD oracle.
    # No UKS production routing; RKS primitive is linked for reduction tests.
    add_executable(planck-udh-zvector
        ${CMAKE_SOURCE_DIR}/tests/udh_zvector.cpp
        ${SRC_DIR}/dft/udh_zvector.cpp
        ${SRC_DIR}/dft/udh_pt2_orbital.cpp
        ${SRC_DIR}/dft/udh_pt2_gradient.cpp
        ${SRC_DIR}/dft/udh_ks_response.cpp
        ${SRC_DIR}/dft/dh_pt2_gradient.cpp
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-udh-zvector PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-udh-zvector ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-udh-zvector libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-udh-zvector OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-udh-zvector PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-udh-zvector COMMAND planck-udh-zvector)

    # U5 detached relaxed spin densities, U4 handoff and RKS reduction.
    add_executable(planck-udh-relaxed-density
        ${CMAKE_SOURCE_DIR}/tests/udh_relaxed_density.cpp
        ${SRC_DIR}/dft/udh_relaxed_density.cpp
        ${SRC_DIR}/dft/udh_zvector.cpp
        ${SRC_DIR}/dft/udh_pt2_orbital.cpp
        ${SRC_DIR}/dft/udh_pt2_gradient.cpp
        ${SRC_DIR}/dft/udh_ks_response.cpp
        ${SRC_DIR}/dft/dh_pt2_gradient.cpp
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-udh-relaxed-density PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-udh-relaxed-density ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-udh-relaxed-density libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-udh-relaxed-density OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-udh-relaxed-density PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-udh-relaxed-density COMMAND planck-udh-relaxed-density)

    # U6 detached pair/nonpair metric W and fixed-AO scalar oracles.
    add_executable(planck-udh-overlap-density
        ${CMAKE_SOURCE_DIR}/tests/udh_overlap_density.cpp
        ${SRC_DIR}/dft/udh_overlap_density.cpp
        ${SRC_DIR}/dft/udh_relaxed_density.cpp
        ${SRC_DIR}/dft/udh_zvector.cpp
        ${SRC_DIR}/dft/udh_pt2_orbital.cpp
        ${SRC_DIR}/dft/udh_pt2_gradient.cpp
        ${SRC_DIR}/dft/udh_ks_response.cpp
        ${SRC_DIR}/dft/dh_pt2_gradient.cpp
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-udh-overlap-density PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-udh-overlap-density ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-udh-overlap-density libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-udh-overlap-density OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-udh-overlap-density PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-udh-overlap-density COMMAND planck-udh-overlap-density)

    # U7 detached spin-resolved ERI tensors and fixed-contract non-XC oracles.
    add_executable(planck-udh-two-particle-density
        ${CMAKE_SOURCE_DIR}/tests/udh_two_particle_density.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/dft/udh_two_particle_density.cpp
        ${SRC_DIR}/dft/udh_relaxed_density.cpp
        ${SRC_DIR}/dft/udh_pt2_gradient.cpp
        ${SRC_DIR}/dft/dh_pt2_gradient.cpp
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-udh-two-particle-density PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-udh-two-particle-density ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-udh-two-particle-density libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-udh-two-particle-density OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-udh-two-particle-density PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-udh-two-particle-density COMMAND planck-udh-two-particle-density)

    # U8a detached complete polarized LDA XC-II, four geometry channels.
    add_executable(planck-udh-xc-ii-lda
        ${CMAKE_SOURCE_DIR}/tests/udh_xc_ii_lda.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/dft/udh_xc_ii.cpp
        ${SRC_DIR}/dft/ks_matrix.cpp
        ${SRC_DIR}/dft/dh_pt2_gradient.cpp
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-udh-xc-ii-lda PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-udh-xc-ii-lda ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-udh-xc-ii-lda libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-udh-xc-ii-lda OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-udh-xc-ii-lda PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-udh-xc-ii-lda COMMAND planck-udh-xc-ii-lda)

    # X3: the KS XC nuclear gradient is bitwise identical at any thread count.
    add_executable(planck-dft-xc-gradient-threads
        ${CMAKE_SOURCE_DIR}/tests/dft_xc_gradient_threads.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/ks_matrix.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-dft-xc-gradient-threads PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-dft-xc-gradient-threads ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-dft-xc-gradient-threads libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-dft-xc-gradient-threads OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-dft-xc-gradient-threads PRIVATE USE_OPENMP)
        add_test(NAME planck-dft-xc-gradient-threads COMMAND planck-dft-xc-gradient-threads)
    endif()

    # U8b detached complete polarized GGA XC-II and Hessian-bearing oracles.
    add_executable(planck-udh-xc-ii-gga
        ${CMAKE_SOURCE_DIR}/tests/udh_xc_ii_gga.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/dft/udh_xc_ii_gga.cpp
        ${SRC_DIR}/dft/dh_pt2_gradient.cpp
        ${SRC_DIR}/dft/ks_matrix.cpp
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-udh-xc-ii-gga PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-udh-xc-ii-gga ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-udh-xc-ii-gga libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-udh-xc-ii-gga OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-udh-xc-ii-gga PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-udh-xc-ii-gga COMMAND planck-udh-xc-ii-gga)

    # U9 common stationary functional, noncanonical amplitudes and Z transfer.
    # Standalone manufactured AO oracle; not a UKS driver/SCF enablement.
    add_executable(planck-udh-stationary-transfer
        ${CMAKE_SOURCE_DIR}/tests/udh_stationary_transfer.cpp
        ${SRC_DIR}/dft/udh_two_particle_density.cpp
        ${SRC_DIR}/dft/udh_overlap_density.cpp
        ${SRC_DIR}/dft/udh_relaxed_density.cpp
        ${SRC_DIR}/dft/udh_zvector.cpp
        ${SRC_DIR}/dft/udh_pt2_orbital.cpp
        ${SRC_DIR}/dft/udh_pt2_gradient.cpp
        ${SRC_DIR}/dft/udh_ks_response.cpp
        ${SRC_DIR}/dft/dh_pt2_gradient.cpp
        ${SRC_DIR}/dft/dft_gradient.cpp
        ${SRC_DIR}/dft/analytic_hessian.cpp
        ${SRC_DIR}/dft/xc_grid.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-udh-stationary-transfer PRIVATE
        ${SRC_DIR} ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-udh-stationary-transfer ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-udh-stationary-transfer libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-udh-stationary-transfer OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-udh-stationary-transfer PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-udh-stationary-transfer COMMAND planck-udh-stationary-transfer)

    add_executable(planck-hgp-quartet-validation
        ${CMAKE_SOURCE_DIR}/tests/hgp_quartet_validation.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    add_executable(planck-os-block-kernel
        ${CMAKE_SOURCE_DIR}/tests/os_block_kernel.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    add_executable(planck-hgp-triangular-contract
        ${CMAKE_SOURCE_DIR}/tests/hgp_triangular_contract.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    add_executable(planck-rys-box-invariance
        ${CMAKE_SOURCE_DIR}/tests/rys_box_invariance.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    add_executable(planck-hgp-benchmark
        ${CMAKE_SOURCE_DIR}/tests/hgp_benchmark.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    add_executable(planck-auto-dispatch-benchmark
        ${CMAKE_SOURCE_DIR}/tests/auto_dispatch_benchmark.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    # Per-angular-momentum-class share of the direct Fock build (C0 of
    # docs/ERI_SHELL_QUARTET_FOCK_BUILD.md). A measurement, not a ctest.
    add_executable(planck-eri-class-share
        ${CMAKE_SOURCE_DIR}/tests/eri_class_share_benchmark.cpp
        ${SRC_DIR}/symmetry/integral_symmetry.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # Compile only the population analyses exercised here; the populations glob
    # also includes ESP and polarizability with unrelated integral/SCF dependencies.
    add_executable(planck-population-analysis
        ${CMAKE_SOURCE_DIR}/tests/population_analysis.cpp
        ${SRC_DIR}/populations/mulliken.cpp
        ${SRC_DIR}/populations/lodwin.cpp
        ${SRC_DIR}/populations/bond-order.cpp
    )

    add_executable(planck-symmetry-units
        ${CMAKE_SOURCE_DIR}/tests/symmetry_units.cpp
        ${SRC_DIR}/symmetry/symmetry.cpp
    )

    add_executable(planck-diis-conditioning
        ${CMAKE_SOURCE_DIR}/tests/diis_conditioning.cpp
    )

    add_executable(planck-semicanonical-rohf
        ${CMAKE_SOURCE_DIR}/tests/semicanonical_rohf.cpp
        ${SRC_DIR}/scf/semicanonical.cpp
    )

    add_executable(planck-fciqmc-walkers
        ${CMAKE_SOURCE_DIR}/tests/fciqmc_walkers.cpp
        ${SRC_DIR}/post_hf/ci/fciqmc.cpp
    )

    # H2.2 (docs/FCIQMC_PARALLEL_REWRITE_SCOPE.md): SpawnAccumulator, the
    # reuse-stable per-bin accumulator that replaces unordered_map in H2.4.
    # Header-only under test -- no fciqmc.cpp, no Eigen library, just the
    # header and its transitive Eigen/Core include.
    add_executable(planck-fciqmc-accumulator
        ${CMAKE_SOURCE_DIR}/tests/fciqmc_accumulator.cpp
    )
    # M1's level-parallel merge candidate is exercised directly by the walker
    # invariant executable.  Link its test target with the same OpenMP runtime
    # as production so this is a real parallel oracle, not a serial fallback.
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-fciqmc-walkers OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-fciqmc-walkers PRIVATE USE_OPENMP)
    endif()

    add_executable(planck-cc-arbitrary-solver
        ${CMAKE_SOURCE_DIR}/tests/cc_arbitrary_solver.cpp
        ${SRC_DIR}/post_hf/cc/common.cpp
        ${SRC_DIR}/post_hf/cc/amplitudes.cpp
        ${SRC_DIR}/post_hf/cc/diis.cpp
        ${SRC_DIR}/post_hf/cc/generated_arbitrary_runtime.cpp
        ${SRC_DIR}/post_hf/cc/solver_arbitrary.cpp
    )

    add_executable(planck-cc-tensor-index
        ${CMAKE_SOURCE_DIR}/tests/cc_tensor_index.cpp
        ${SRC_DIR}/post_hf/cc/common.cpp
    )

    # Exercise the production Release contract even in a Debug build. Unlike
    # ordinary tests, this fixture must compile its inline accessors with NDEBUG
    # too; it uses explicit checks rather than assert().
    add_executable(planck-cc-tensor-validation
        ${CMAKE_SOURCE_DIR}/tests/cc_tensor_validation.cpp
        ${SRC_DIR}/post_hf/cc/common.cpp
        ${SRC_DIR}/post_hf/cc/amplitudes.cpp
    )
    target_include_directories(planck-cc-tensor-validation PRIVATE ${SRC_DIR} ${eigen_SOURCE_DIR})
    target_compile_definitions(planck-cc-tensor-validation PRIVATE NDEBUG)
    set_source_files_properties(${CMAKE_SOURCE_DIR}/tests/cc_tensor_validation.cpp
        PROPERTIES COMPILE_OPTIONS -DNDEBUG)
    set_target_properties(planck-cc-tensor-validation PROPERTIES
        CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    add_test(NAME planck-cc-tensor-validation COMMAND planck-cc-tensor-validation)

    # cc_gemm_contract staircase (R3b) against a reference loop.
    add_executable(planck-cc-gemm-contract
        ${CMAKE_SOURCE_DIR}/tests/cc_gemm_contract.cpp
        ${SRC_DIR}/post_hf/cc/common.cpp
    )

    add_executable(planck-cc-ucc-denominator
        ${CMAKE_SOURCE_DIR}/tests/cc_ucc_denominator.cpp
        ${SRC_DIR}/post_hf/cc/common.cpp
        ${SRC_DIR}/post_hf/cc/amplitudes.cpp
    )

    # U3.1 spin-blocked ERI cache. ucc_blocks.cpp needs only transform_eri, but
    # integrals.cpp shares a TU with ensure_eri/_compute_2e, so the integral and
    # basis sources come along -- the same reason and the same list as
    # planck-transform-eri above. tensor_backend_state.cpp supplies
    # detail::append_block_memory.
    add_executable(planck-cc-ucc-spin-blocks
        ${CMAKE_SOURCE_DIR}/tests/cc_ucc_spin_blocks.cpp
        ${SRC_DIR}/post_hf/cc/common.cpp
        ${SRC_DIR}/post_hf/cc/amplitudes.cpp
        ${SRC_DIR}/post_hf/cc/ucc_blocks.cpp
        ${SRC_DIR}/post_hf/cc/tensor_backend_state.cpp
        ${SRC_DIR}/post_hf/cc/mo_blocks.cpp
        ${SRC_DIR}/post_hf/integrals.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    add_executable(planck-cc-all-sectors-bundle
        ${CMAKE_SOURCE_DIR}/tests/cc_all_sectors_bundle.cpp
        ${SRC_DIR}/post_hf/cc/common.cpp
        ${SRC_DIR}/post_hf/cc/amplitudes.cpp
        ${SRC_DIR}/post_hf/cc/solver_arbitrary.cpp
        ${SRC_DIR}/post_hf/cc/diis.cpp
        ${SRC_DIR}/post_hf/cc/generated_arbitrary_runtime.cpp
        ${SRC_DIR}/post_hf/cc/generated_arbitrary_prepare.cpp
        ${SRC_DIR}/post_hf/cc/ucc_blocks.cpp
        ${SRC_DIR}/post_hf/cc/tensor_backend_state.cpp
        ${SRC_DIR}/post_hf/cc/mo_blocks.cpp
        ${SRC_DIR}/post_hf/integrals.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    # C0: seed_arbitrary_order_amplitudes must apply a seed's higher Sz
    # sectors, not just by_rank -- same dependency list as
    # planck-cc-all-sectors-bundle, since both need the full
    # generated-arbitrary-order state machinery to link.
    add_executable(planck-cc-amplitude-sector-seed
        ${CMAKE_SOURCE_DIR}/tests/cc_amplitude_sector_seed.cpp
        ${SRC_DIR}/post_hf/cc/common.cpp
        ${SRC_DIR}/post_hf/cc/amplitudes.cpp
        ${SRC_DIR}/post_hf/cc/solver_arbitrary.cpp
        ${SRC_DIR}/post_hf/cc/diis.cpp
        ${SRC_DIR}/post_hf/cc/generated_arbitrary_runtime.cpp
        ${SRC_DIR}/post_hf/cc/generated_arbitrary_prepare.cpp
        ${SRC_DIR}/post_hf/cc/ucc_blocks.cpp
        ${SRC_DIR}/post_hf/cc/tensor_backend_state.cpp
        ${SRC_DIR}/post_hf/cc/mo_blocks.cpp
        ${SRC_DIR}/post_hf/integrals.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    add_executable(planck-cc-amplitude-checkpoint
        ${CMAKE_SOURCE_DIR}/tests/cc_amplitude_checkpoint.cpp
        ${SRC_DIR}/post_hf/cc/common.cpp
        ${SRC_DIR}/post_hf/cc/amplitudes.cpp
        ${SRC_DIR}/post_hf/cc/cc_amplitude_checkpoint.cpp
    )

    add_executable(planck-cc-spatial-amplitude-projection
        ${CMAKE_SOURCE_DIR}/tests/cc_spatial_amplitude_projection.cpp
        ${SRC_DIR}/post_hf/cc/common.cpp
        ${SRC_DIR}/post_hf/cc/amplitudes.cpp
    )

    add_executable(planck-spherical-transform
        ${CMAKE_SOURCE_DIR}/tests/spherical_transform.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
    )

    add_executable(planck-spherical-density-lift
        ${CMAKE_SOURCE_DIR}/tests/spherical_density_lift.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
    )

    # Characterization test for the whole-ERI Cartesian→spherical transform.
    # Links only the spherical transform sources (lightweight).
    add_executable(planck-transform-eri-sph
        ${CMAKE_SOURCE_DIR}/tests/transform_eri_sph_unit.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
    )

    # Characterization test for the AO→MO four-index transform (transform_eri).
    # Pulls the integral sources because integrals.cpp shares a TU with
    # ensure_eri/_compute_2e; only transform_eri is exercised by the test.
    add_executable(planck-transform-eri
        ${CMAKE_SOURCE_DIR}/tests/transform_eri_unit.cpp
        ${SRC_DIR}/post_hf/integrals.cpp
        # integrals.cpp references transform_eri_ri (ri_eri.cpp) since Step 2.
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )

    # Structural test for the RI auxiliary basis loader (no PySCF reference
    # values — this is the file-I/O and shell-construction gate, not a
    # validation against any specific shipped aux basis).
    add_executable(planck-aux-basis-load
        ${CMAKE_SOURCE_DIR}/tests/aux_basis_load.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/lookup/elements.cpp
    )

    # Analytical + structural test for the RI 2-center Coulomb metric (P|Q).
    # Validates against closed-form s-Gaussian integrals plus symmetry /
    # positive-definiteness on the shipped cc-pVDZ-RIFIT aux basis.
    add_executable(planck-ri-2c-eri
        ${CMAKE_SOURCE_DIR}/tests/ri_2c_eri.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        # ri_eri.cpp builds the spherical aux map (cart_to_sph_block; L = 6 via
        # the recurrence), docs/RI_SPHERICAL_AUX.md.
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # Native RI 3-center (mu nu | P) gate, validated against local PySCF.
    add_executable(planck-ri-3c-eri
        ${CMAKE_SOURCE_DIR}/tests/ri_3c_eri.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # Step 2 seam: transform_eri_ri must reproduce the dense transform_eri.
    # Self-contained (no PySCF), so it is registered as a ctest below.
    add_executable(planck-ri-transform-equivalence
        ${CMAKE_SOURCE_DIR}/tests/ri_transform_equivalence.cpp
        ${SRC_DIR}/post_hf/integrals.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # RG2.1: RI-MP2 gradient fitted 3-index density (Γ3) re-gram check.
    add_executable(planck-ri-gamma3
        ${CMAKE_SOURCE_DIR}/tests/ri_gamma3.cpp
        ${SRC_DIR}/post_hf/integrals.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # RG3.3: RI Lagrangian imat vs dense imat.
    add_executable(planck-ri-imat
        ${CMAKE_SOURCE_DIR}/tests/ri_imat.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # RG3.1: RI-fitted RHF CPHF orbital Hessian vs dense A.
    add_executable(planck-ri-cphf-matrix
        ${CMAKE_SOURCE_DIR}/tests/ri_cphf_matrix.cpp
        ${BASE_SRC} ${DFT_LIB_SRC} ${LOOKUP_SRC} ${SYMM_SRC} ${BASIS_SRC}
        ${INT_SRC} ${IO_SRC} ${SCF_SRC} ${SOLVATION_SRC} ${POPULATIONS_SRC} ${BSSE_SRC}
        ${POSTHF_DFT_SRC} ${GRADIENT_SRC} ${OPT_SRC} ${FREQ_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # RG2.2: RI-MP2 gradient two-electron term vs dense two_e_terms.
    add_executable(planck-ri-two-electron-gradient
        ${CMAKE_SOURCE_DIR}/tests/ri_two_electron_gradient.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # Step J0: RI-JK builder harness. Same self-contained fixture; the RI J/K
    # equivalence assertions land in J1/J3.
    add_executable(planck-ri-jk-equivalence
        ${CMAKE_SOURCE_DIR}/tests/ri_jk_equivalence.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # G0/G1: RI caches must rebuild when the geometry moves.
    add_executable(planck-ri-cache-invalidation
        ${CMAKE_SOURCE_DIR}/tests/ri_cache_invalidation.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # RG0: finite-difference oracle for the 3-center derivative d/dR (μν|Q),
    # the reference the analytic RI-MP2-gradient derivative (RG1) is gated on.
    add_executable(planck-ri-3c-derivative-fd
        ${CMAKE_SOURCE_DIR}/tests/ri_3c_derivative_fd.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # RI 3c/2c second derivatives against FD (docs/RI_JK_HESSIAN.md, second-derivative loops).
    add_executable(planck-ri-derivative2-fd
        ${CMAKE_SOURCE_DIR}/tests/ri_derivative2_fd.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # Explicit RI-JK Hessian against FD of the RI-JK gradient (docs/RI_JK_HESSIAN.md, explicit RI Hessian).
    add_executable(planck-ri-jk-hessian-fd
        ${CMAKE_SOURCE_DIR}/tests/ri_jk_hessian_fd.cpp
        ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/rifit.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    # Contract test for the working-state rebuild helper that will drive
    # spherical geomopt and freq in Phase 3. Currently the helper has no live
    # caller (the driver keeps its inline copy for ordering reasons around the
    # checkpoint path); this test is the contract that pins its behavior.
    add_executable(planck-working-state-rebuild
        ${CMAKE_SOURCE_DIR}/tests/working_state_rebuild.cpp
        ${SRC_DIR}/scf/working_state.cpp
        # _compute_potential includes the electric-field dipole contribution.
        ${SRC_DIR}/populations/multipole.cpp
        ${SRC_DIR}/integrals/ecp.cpp
        ${SRC_DIR}/symmetry/symmetry.cpp
        ${SRC_DIR}/symmetry/integral_symmetry.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    add_executable(planck-group-operations
        ${CMAKE_SOURCE_DIR}/tests/group_operations.cpp
        ${SRC_DIR}/symmetry/group_operations.cpp
        ${SRC_DIR}/symmetry/symmetry.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        # group_operations.cpp now computes the Cartesian overlap to correct O_R into
        # the spherical AO basis (Step 1', spherical full-symmetry), so it needs the
        # integral engine.
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    add_executable(planck-fock-symmetrization
        ${CMAKE_SOURCE_DIR}/tests/fock_symmetrization.cpp
        ${SRC_DIR}/symmetry/fock_symmetrization.cpp
        ${SRC_DIR}/symmetry/group_operations.cpp
        ${SRC_DIR}/symmetry/symmetry.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        # group_operations.cpp needs the integral engine (Cartesian overlap) for the
        # spherical O_R correction (Step 1').
        ${SRC_DIR}/integrals/os.cpp
        ${SRC_DIR}/integrals/hgp.cpp
        ${SRC_DIR}/integrals/rys.cpp
        ${SRC_DIR}/integrals/rys_roots.cpp
        ${SRC_DIR}/integrals/screening.cpp
        ${SRC_DIR}/integrals/shellpair.cpp
        ${LOOKUP_SRC}
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
    )

    add_executable(planck-symm-fock-benchmark
        ${CMAKE_SOURCE_DIR}/tests/symm_fock_benchmark.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
        ${SRC_DIR}/symmetry/hgp_symm.cpp
        ${SRC_DIR}/symmetry/os_symm.cpp
        ${SRC_DIR}/symmetry/rys_symm.cpp
        ${SRC_DIR}/symmetry/fock_symmetrization.cpp
        ${SRC_DIR}/symmetry/group_operations.cpp
        ${SRC_DIR}/symmetry/integral_symmetry.cpp
        ${SRC_DIR}/symmetry/symmetry.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
    )

    add_executable(planck-symm-fock-equivalence
        ${CMAKE_SOURCE_DIR}/tests/symm_fock_equivalence.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
        ${SRC_DIR}/symmetry/os_symm.cpp
        ${SRC_DIR}/symmetry/rys_symm.cpp
        ${SRC_DIR}/symmetry/fock_symmetrization.cpp
        ${SRC_DIR}/symmetry/group_operations.cpp
        ${SRC_DIR}/symmetry/symmetry.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
    )

    target_include_directories(planck-casscf-internal PRIVATE
        ${SRC_DIR}
        ${MSYM_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-dft-grid-invariants PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-dft-functional-support PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
    )

    target_include_directories(planck-dft-fxc-selfcheck PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
    )

    target_include_directories(planck-dft-kxc-selfcheck PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
    )


    target_include_directories(planck-dft-gga-hessian-selfcheck PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
    )

    target_include_directories(planck-dft-gga-polarized-fxc-ordering PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
    )

    target_include_directories(planck-dft-gga-polarized-hessian-selfcheck PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
    )

    target_include_directories(planck-dft-hessian-vector-packing PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-dft-analytic-hessian-production PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-dh-eq41-xc-response PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-dft-analytic-hessian-polarized-production PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-dft-density-response-linearity PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-eri-derivative-kernels PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-multipole-integrals PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-hgp-engine-smoke PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-compute-2e PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-fock-accumulate PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-esp-points PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-dft-coulomb-response PRIVATE
        ${SRC_DIR}
        ${LIBXC_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-hgp-quartet-validation PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-os-block-kernel PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-hgp-triangular-contract PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-rys-box-invariance PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-hgp-benchmark PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-auto-dispatch-benchmark PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-eri-class-share PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-population-analysis PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-symmetry-units PRIVATE
        ${SRC_DIR}
        ${MSYM_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-diis-conditioning PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-semicanonical-rohf PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-fciqmc-walkers PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-fciqmc-accumulator PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-cc-arbitrary-solver PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-cc-tensor-index PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )
    target_include_directories(planck-cc-gemm-contract PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-cc-ucc-denominator PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-cc-ucc-spin-blocks PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-cc-all-sectors-bundle PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-cc-amplitude-sector-seed PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-cc-amplitude-checkpoint PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-cc-spatial-amplitude-projection PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-group-operations PRIVATE
        ${SRC_DIR}
        ${MSYM_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-fock-symmetrization PRIVATE
        ${SRC_DIR}
        ${MSYM_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-symm-fock-benchmark PRIVATE
        ${SRC_DIR}
        ${MSYM_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-symm-fock-equivalence PRIVATE
        ${SRC_DIR}
        ${MSYM_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-spherical-transform PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-spherical-density-lift PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-transform-eri-sph PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-transform-eri PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-aux-basis-load PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-ri-2c-eri PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-ri-3c-eri PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-ri-transform-equivalence PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-ri-gamma3 PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-ri-imat PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    # Full stack: the orbital-Hessian operator goes through SCF::two_electron_fock.
    target_include_directories(planck-ri-cphf-matrix PRIVATE ${SRC_DIR} ${CMAKE_BINARY_DIR}
        ${MSYM_INSTALL_DIR}/include ${LIBXC_INSTALL_DIR}/include ${eigen_SOURCE_DIR})
    target_link_libraries(planck-ri-cphf-matrix ${MSYM_INSTALL_DIR}/lib/libmsym.a ${LIBXC_INSTALL_DIR}/lib/libxc.a)
    add_dependencies(planck-ri-cphf-matrix libmsym libxc)
    target_compile_definitions(planck-ri-cphf-matrix PRIVATE USING_Libxc PLANCK_CC_MAXORDER=${PLANCK_CC_MAXORDER}
        PLANCK_CC_ARBITRARY_LOWER_RANKS=${_planck_cc_arb_lower} PLANCK_CC_DRESS_OPERATORS=${_planck_cc_dressed})
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-ri-cphf-matrix OpenMP::OpenMP_CXX)
    endif()

    target_include_directories(planck-ri-two-electron-gradient PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-ri-jk-equivalence PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-ri-cache-invalidation PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-ri-3c-derivative-fd PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-ri-derivative2-fd PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-ri-jk-hessian-fd PRIVATE
        ${SRC_DIR}
        ${eigen_SOURCE_DIR}
    )

    target_include_directories(planck-working-state-rebuild PRIVATE
        ${SRC_DIR}
        ${MSYM_INSTALL_DIR}/include
        ${eigen_SOURCE_DIR}
    )

    set_target_properties(planck-casscf-internal PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-grid-invariants PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-functional-support PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-fxc-selfcheck PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-kxc-selfcheck PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )


    set_target_properties(planck-dft-gga-hessian-selfcheck PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-gga-polarized-fxc-ordering PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-gga-polarized-hessian-selfcheck PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-hessian-vector-packing PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-analytic-hessian-production PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dh-eq41-xc-response PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-analytic-hessian-polarized-production PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-density-response-linearity PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-eri-derivative-kernels PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-multipole-integrals PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-hgp-engine-smoke PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-compute-2e PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-fock-accumulate PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-esp-points PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-dft-coulomb-response PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-hgp-quartet-validation PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-os-block-kernel PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-hgp-triangular-contract PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-rys-box-invariance PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-hgp-benchmark PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-auto-dispatch-benchmark PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    set_target_properties(planck-eri-class-share PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-population-analysis PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-diis-conditioning PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-semicanonical-rohf PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-symmetry-units PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-cc-arbitrary-solver PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-cc-tensor-index PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-cc-gemm-contract PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-cc-ucc-denominator PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-cc-ucc-spin-blocks PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-cc-all-sectors-bundle PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-cc-amplitude-sector-seed PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-cc-amplitude-checkpoint PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-cc-spatial-amplitude-projection PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-spherical-transform PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-spherical-density-lift PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-transform-eri-sph PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-transform-eri PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-aux-basis-load PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-ri-2c-eri PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-working-state-rebuild PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-group-operations PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-fock-symmetrization PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    set_target_properties(planck-symm-fock-equivalence PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )

    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-multipole-integrals OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-multipole-integrals PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-hgp-engine-smoke OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-hgp-engine-smoke PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-compute-2e OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-compute-2e PRIVATE USE_OPENMP)
        target_link_libraries(planck-fock-accumulate OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-fock-accumulate PRIVATE USE_OPENMP)
        target_link_libraries(planck-esp-points OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-esp-points PRIVATE USE_OPENMP)
        target_link_libraries(planck-dft-coulomb-response OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-dft-coulomb-response PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-hgp-quartet-validation OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-hgp-quartet-validation PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-os-block-kernel OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-os-block-kernel PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-hgp-triangular-contract OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-hgp-triangular-contract PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-rys-box-invariance OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-rys-box-invariance PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-hgp-benchmark OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-hgp-benchmark PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-auto-dispatch-benchmark OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-auto-dispatch-benchmark PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-eri-class-share OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-eri-class-share PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-transform-eri OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-transform-eri PRIVATE USE_OPENMP)
    endif()
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-transform-eri-sph OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-transform-eri-sph PRIVATE USE_OPENMP)
    endif()

    target_link_libraries(planck-casscf-internal
        ${MSYM_INSTALL_DIR}/lib/libmsym.a
    )
    add_dependencies(planck-casscf-internal libmsym)

    target_link_libraries(planck-symmetry-units
        ${MSYM_INSTALL_DIR}/lib/libmsym.a
    )
    add_dependencies(planck-symmetry-units libmsym)

    target_link_libraries(planck-group-operations
        ${MSYM_INSTALL_DIR}/lib/libmsym.a
    )
    add_dependencies(planck-group-operations libmsym)

    target_link_libraries(planck-working-state-rebuild
        ${MSYM_INSTALL_DIR}/lib/libmsym.a
    )
    add_dependencies(planck-working-state-rebuild libmsym)

    target_link_libraries(planck-fock-symmetrization
        ${MSYM_INSTALL_DIR}/lib/libmsym.a
    )
    add_dependencies(planck-fock-symmetrization libmsym)

    target_link_libraries(planck-symm-fock-benchmark
        ${MSYM_INSTALL_DIR}/lib/libmsym.a
    )
    add_dependencies(planck-symm-fock-benchmark libmsym)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-symm-fock-benchmark OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-symm-fock-benchmark PRIVATE USE_OPENMP)
    endif()

    target_link_libraries(planck-symm-fock-equivalence
        ${MSYM_INSTALL_DIR}/lib/libmsym.a
    )
    add_dependencies(planck-symm-fock-equivalence libmsym)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-symm-fock-equivalence OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-symm-fock-equivalence PRIVATE USE_OPENMP)
    endif()

    target_link_libraries(planck-dft-functional-support
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dft-functional-support libxc)

    target_link_libraries(planck-dft-fxc-selfcheck
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dft-fxc-selfcheck libxc)

    target_link_libraries(planck-dft-kxc-selfcheck
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dft-kxc-selfcheck libxc)

    target_link_libraries(planck-dft-gga-hessian-selfcheck
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dft-gga-hessian-selfcheck libxc)

    target_link_libraries(planck-dft-gga-polarized-fxc-ordering
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dft-gga-polarized-fxc-ordering libxc)

    target_link_libraries(planck-dft-gga-polarized-hessian-selfcheck
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dft-gga-polarized-hessian-selfcheck libxc)

    target_link_libraries(planck-dft-density-response-linearity
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dft-density-response-linearity libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-dft-density-response-linearity OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-dft-density-response-linearity PRIVATE USE_OPENMP)
    endif()

    target_link_libraries(planck-dft-analytic-hessian-production
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dft-analytic-hessian-production libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-dft-analytic-hessian-production OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-dft-analytic-hessian-production PRIVATE USE_OPENMP)
    endif()

    target_link_libraries(planck-dh-eq41-xc-response
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dh-eq41-xc-response libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-dh-eq41-xc-response OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-dh-eq41-xc-response PRIVATE USE_OPENMP)
    endif()

    target_link_libraries(planck-dh-pt2-amplitude-density
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dh-pt2-amplitude-density libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-dh-pt2-amplitude-density OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-dh-pt2-amplitude-density PRIVATE USE_OPENMP)
    endif()

    target_link_libraries(planck-dft-coulomb-response
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dft-coulomb-response libxc)

    target_link_libraries(planck-dft-analytic-hessian-polarized-production
        ${LIBXC_INSTALL_DIR}/lib/libxc.a
    )
    add_dependencies(planck-dft-analytic-hessian-polarized-production libxc)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-dft-analytic-hessian-polarized-production OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-dft-analytic-hessian-polarized-production PRIVATE USE_OPENMP)
    endif()

    add_test(
        NAME planck-casscf-internal
        COMMAND planck-casscf-internal
    )

    add_test(
        NAME planck-dft-grid-invariants
        COMMAND planck-dft-grid-invariants
    )

    add_test(
        NAME planck-dft-functional-support
        COMMAND planck-dft-functional-support
    )

    add_test(
        NAME planck-dft-fxc-selfcheck
        COMMAND planck-dft-fxc-selfcheck
    )

    add_test(
        NAME planck-dft-kxc-selfcheck
        COMMAND planck-dft-kxc-selfcheck
    )

    add_test(
        NAME planck-dft-gga-hessian-selfcheck
        COMMAND planck-dft-gga-hessian-selfcheck
    )

    add_test(
        NAME planck-dft-gga-polarized-fxc-ordering
        COMMAND planck-dft-gga-polarized-fxc-ordering
    )

    add_test(
        NAME planck-dft-gga-polarized-hessian-selfcheck
        COMMAND planck-dft-gga-polarized-hessian-selfcheck
    )

    add_test(
        NAME planck-dft-hessian-vector-packing
        COMMAND planck-dft-hessian-vector-packing
    )

    add_test(
        NAME planck-dft-analytic-hessian-production
        COMMAND planck-dft-analytic-hessian-production
    )

    add_test(
        NAME planck-dh-eq41-xc-response
        COMMAND planck-dh-eq41-xc-response
    )

    add_test(
        NAME planck-dft-analytic-hessian-polarized-production
        COMMAND planck-dft-analytic-hessian-polarized-production
    )

    add_test(
        NAME planck-dft-density-response-linearity
        COMMAND planck-dft-density-response-linearity
    )

    add_test(
        NAME planck-eri-derivative-kernels
        COMMAND planck-eri-derivative-kernels
    )

    add_test(
        NAME planck-multipole-integrals
        COMMAND planck-multipole-integrals
    )

    add_test(
        NAME planck-hgp-engine-smoke
        COMMAND planck-hgp-engine-smoke
    )

    add_test(
        NAME planck-compute-2e
        COMMAND planck-compute-2e
    )

    add_test(
        NAME planck-fciqmc-walkers
        COMMAND planck-fciqmc-walkers
    )

    add_test(
        NAME planck-fciqmc-accumulator
        COMMAND planck-fciqmc-accumulator
    )

    # Gates the statistical-assertion machinery (metric_within_sigma + the
    # blocking analysis), not any physics. Pure Python, no build dependency.
    if(Python3_Interpreter_FOUND)
        add_test(
            NAME planck-statistical-gate
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/statistical_gate.py
        )
    endif()

    add_test(
        NAME planck-fock-accumulate
        COMMAND planck-fock-accumulate
    )

    add_test(
        NAME planck-boys-vec
        COMMAND planck-boys-vec
    )

    add_test(
        NAME planck-rys-roots
        COMMAND planck-rys-roots
    )

    add_test(
        NAME planck-esp-points
        COMMAND planck-esp-points
    )

    # ECP nuclear derivative vs finite differences (docs/DEF2_ECP.md step 5a).
    add_executable(planck-ecp-gradient-fd
        ${CMAKE_SOURCE_DIR}/tests/ecp_gradient_fd.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-ecp-gradient-fd PRIVATE ${SRC_DIR} ${eigen_SOURCE_DIR})
    set_target_properties(planck-ecp-gradient-fd PROPERTIES
        CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-ecp-gradient-fd OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-ecp-gradient-fd PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-ecp-gradient-fd COMMAND planck-ecp-gradient-fd)

    # Analytic Hessian 1e and ERI terms vs finite differences
    # (docs/ANALYTIC_HESSIAN.md steps 5-6).
    add_executable(planck-hessian-terms
        ${CMAKE_SOURCE_DIR}/tests/hessian_terms_fd.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-hessian-terms PRIVATE ${SRC_DIR} ${eigen_SOURCE_DIR})
    set_target_properties(planck-hessian-terms PROPERTIES
        CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-hessian-terms OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-hessian-terms PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-hessian-terms COMMAND planck-hessian-terms)

    # PCM cavity-gradient terms vs finite differences
    # (docs/PCM_GEOMETRY.md step 4b).
    add_executable(planck-pcm-cavity-gradient-fd
        ${CMAKE_SOURCE_DIR}/tests/pcm_cavity_gradient_fd.cpp
        ${SRC_DIR}/solvation/pcm.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-pcm-cavity-gradient-fd PRIVATE ${SRC_DIR} ${eigen_SOURCE_DIR})
    set_target_properties(planck-pcm-cavity-gradient-fd PROPERTIES
        CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-pcm-cavity-gradient-fd OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-pcm-cavity-gradient-fd PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-pcm-cavity-gradient-fd COMMAND planck-pcm-cavity-gradient-fd)

    # PCM integral gradient term (grad_qv) vs finite differences
    # (docs/PCM_GEOMETRY.md step 4c).
    add_executable(planck-pcm-qv-gradient-fd
        ${CMAKE_SOURCE_DIR}/tests/pcm_qv_gradient_fd.cpp
        ${CMAKE_SOURCE_DIR}/tests/require_boys_library.cpp
        ${SRC_DIR}/solvation/pcm.cpp
        ${SRC_DIR}/basis/basis.cpp
        ${SRC_DIR}/basis/gaussian.cpp
        ${SRC_DIR}/basis/gbs_parser.cpp
        ${SRC_DIR}/basis/spherical.cpp
        ${SRC_DIR}/basis/spherical_recurrence.cpp
        ${INT_SRC}
        ${LOOKUP_SRC}
    )
    target_include_directories(planck-pcm-qv-gradient-fd PRIVATE ${SRC_DIR} ${eigen_SOURCE_DIR})
    set_target_properties(planck-pcm-qv-gradient-fd PROPERTIES
        CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    if(USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(planck-pcm-qv-gradient-fd OpenMP::OpenMP_CXX)
        target_compile_definitions(planck-pcm-qv-gradient-fd PRIVATE USE_OPENMP)
    endif()
    add_test(NAME planck-pcm-qv-gradient-fd COMMAND planck-pcm-qv-gradient-fd)

    add_test(
        NAME planck-dft-coulomb-response
        COMMAND planck-dft-coulomb-response
    )

    add_test(
        NAME planck-hgp-quartet-validation
        COMMAND planck-hgp-quartet-validation
    )

    add_test(
        NAME planck-os-block-kernel
        COMMAND planck-os-block-kernel
    )

    add_test(
        NAME planck-hgp-triangular-contract
        COMMAND planck-hgp-triangular-contract
    )

    add_test(
        NAME planck-rys-box-invariance
        COMMAND planck-rys-box-invariance
    )

    add_test(
        NAME planck-population-analysis
        COMMAND planck-population-analysis
    )

    add_test(
        NAME planck-diis-conditioning
        COMMAND planck-diis-conditioning
    )

    add_test(
        NAME planck-semicanonical-rohf
        COMMAND planck-semicanonical-rohf
    )

    add_test(
        NAME planck-symmetry-units
        COMMAND planck-symmetry-units
    )

    add_test(
        NAME planck-cc-arbitrary-solver
        COMMAND planck-cc-arbitrary-solver
    )

    add_test(
        NAME planck-cc-tensor-index
        COMMAND planck-cc-tensor-index
    )

    add_test(
        NAME planck-cc-gemm-contract
        COMMAND planck-cc-gemm-contract
    )

    add_test(
        NAME planck-cc-ucc-denominator
        COMMAND planck-cc-ucc-denominator
    )

    add_test(
        NAME planck-cc-ucc-spin-blocks
        COMMAND planck-cc-ucc-spin-blocks
    )

    add_test(
        NAME planck-cc-all-sectors-bundle
        COMMAND planck-cc-all-sectors-bundle
    )

    add_test(
        NAME planck-cc-amplitude-sector-seed
        COMMAND planck-cc-amplitude-sector-seed
    )

    add_test(
        NAME planck-cc-amplitude-checkpoint
        COMMAND planck-cc-amplitude-checkpoint
    )

    add_test(
        NAME planck-cc-spatial-amplitude-projection
        COMMAND planck-cc-spatial-amplitude-projection
    )

    add_test(
        NAME planck-spherical-transform
        COMMAND planck-spherical-transform
    )

    add_test(
        NAME planck-spherical-density-lift
        COMMAND planck-spherical-density-lift
    )

    add_test(
        NAME planck-transform-eri-sph
        COMMAND planck-transform-eri-sph
    )

    add_test(
        NAME planck-transform-eri
        COMMAND planck-transform-eri
    )

    # These two read RI auxiliary basis files via the relative path
    # `basis-sets/...`, which only resolves from the repository root, so run
    # them from there (matching the regression tests below).
    add_test(
        NAME planck-aux-basis-load
        COMMAND planck-aux-basis-load
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-2c-eri
        COMMAND planck-ri-2c-eri
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-transform-equivalence
        COMMAND planck-ri-transform-equivalence
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-gamma3
        COMMAND planck-ri-gamma3
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-imat
        COMMAND planck-ri-imat
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-cphf-matrix
        COMMAND planck-ri-cphf-matrix
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-two-electron-gradient
        COMMAND planck-ri-two-electron-gradient
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-jk-equivalence
        COMMAND planck-ri-jk-equivalence
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-cache-invalidation
        COMMAND planck-ri-cache-invalidation
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-3c-derivative-fd
        COMMAND planck-ri-3c-derivative-fd
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-derivative2-fd
        COMMAND planck-ri-derivative2-fd
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-ri-jk-hessian-fd
        COMMAND planck-ri-jk-hessian-fd
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )

    add_test(
        NAME planck-working-state-rebuild
        COMMAND planck-working-state-rebuild
    )

    add_test(
        NAME planck-group-operations
        COMMAND planck-group-operations
    )

    add_test(
        NAME planck-fock-symmetrization
        COMMAND planck-fock-symmetrization
    )

    add_test(
        NAME planck-dh-pt2-amplitude-density
        COMMAND planck-dh-pt2-amplitude-density
    )

    add_test(
        NAME planck-symm-fock-equivalence
        COMMAND planck-symm-fock-equivalence
    )

endif()

if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    set(PLANCK_PYSCF_PYTHON "" CACHE FILEPATH
        "Python interpreter with PySCF installed for tests/pyscf")
    set(_planck_pyscf_default "${CMAKE_SOURCE_DIR}/tests/pyscf/.venv/bin/python")
    if(NOT PLANCK_PYSCF_PYTHON)
        if(EXISTS "${_planck_pyscf_default}")
            set(PLANCK_PYSCF_PYTHON "${_planck_pyscf_default}")
        else()
            set(PLANCK_PYSCF_PYTHON "${Python3_EXECUTABLE}")
        endif()
    endif()

    execute_process(
        COMMAND ${PLANCK_PYSCF_PYTHON} -c "import pyscf"
        RESULT_VARIABLE PLANCK_PYSCF_IMPORT_RESULT
        OUTPUT_QUIET
        ERROR_QUIET
    )

    add_test(
        NAME planck-regression-smoke
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/run_regressions.py
                --build-dir ${CMAKE_BINARY_DIR}
                --suite smoke
    )

    add_test(
        NAME planck-dft-gradient-fd
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/dft_gradient_fd.py
                --build-dir ${CMAKE_BINARY_DIR}
    )

    add_test(
        NAME planck-regression-core
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/run_regressions.py
                --build-dir ${CMAKE_BINARY_DIR}
                --suite core
    )

    add_test(
        NAME planck-regression-extended
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/run_regressions.py
                --build-dir ${CMAKE_BINARY_DIR}
                --suite extended
    )

    add_custom_target(regression-smoke
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/run_regressions.py
                --build-dir ${CMAKE_BINARY_DIR}
                --suite smoke
        DEPENDS hartree-fock
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        USES_TERMINAL
    )

    add_custom_target(regression-core
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/run_regressions.py
                --build-dir ${CMAKE_BINARY_DIR}
                --suite core
        DEPENDS hartree-fock
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        USES_TERMINAL
    )

    add_custom_target(regression-extended
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/run_regressions.py
                --build-dir ${CMAKE_BINARY_DIR}
                --suite extended
        DEPENDS hartree-fock
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        USES_TERMINAL
    )

    add_custom_target(teaching-site
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/docs/build_teaching_site.py
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        USES_TERMINAL
    )

    if(PLANCK_PYSCF_IMPORT_RESULT EQUAL 0)
        add_test(
            NAME planck-pyscf-equivalence
            COMMAND ${PLANCK_PYSCF_PYTHON}
                    ${CMAKE_SOURCE_DIR}/tests/pyscf/run_all.py
                    --python ${PLANCK_PYSCF_PYTHON}
        )

        add_custom_target(pyscf-equivalence
            COMMAND ${PLANCK_PYSCF_PYTHON}
                    ${CMAKE_SOURCE_DIR}/tests/pyscf/run_all.py
                    --python ${PLANCK_PYSCF_PYTHON}
            DEPENDS hartree-fock
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            USES_TERMINAL
        )
    else()
        message(STATUS
            "PySCF tests : skipped (set PLANCK_PYSCF_PYTHON to a Python with PySCF installed)")
    endif()
endif()

# ── Basis set fetcher ─────────────────────────────────────────────────────────
# Reads basis-sets/basis at configure time; for each name that is not yet on
# disk, emits a custom command that runs:
#   bse get-basis <name> > basis-sets/<name>
# The ALL target runs automatically during the normal build; already-present
# files are never re-fetched.  Manual trigger: cmake --build build --target fetch-basis-sets
# file(STRINGS "${CMAKE_SOURCE_DIR}/basis-sets/basis" _BASIS_NAMES)

# set(_BASIS_OUTPUTS "")
# foreach(_bname IN LISTS _BASIS_NAMES)
#     string(STRIP "${_bname}" _bname)
#     if(_bname STREQUAL "")
#         continue()
#     endif()
#     set(_bfile "${CMAKE_SOURCE_DIR}/basis-sets/${_bname}")
#     add_custom_command(
#         OUTPUT  "${_bfile}"
#         COMMAND ${CMAKE_COMMAND}
#                 -D BSE_NAME=${_bname}
#                 -D BSE_OUT=${_bfile}
#                 -P ${CMAKE_SOURCE_DIR}/cmake/fetch_basis.cmake
#         COMMENT "Fetching basis set: ${_bname}"
#         VERBATIM
#     )
#     list(APPEND _BASIS_OUTPUTS "${_bfile}")
# endforeach()

# add_custom_target(fetch-basis-sets ALL
#     DEPENDS ${_BASIS_OUTPUTS}
# )

# add_dependencies(hartree-fock fetch-basis-sets)

# Every test reads basis sets from the source tree, not the install prefix:
# an uninstalled build (CI) has none there, and an older install can predate
# newer sets (def2). Appended, so per-test ENVIRONMENT entries are kept.
if(BUILD_TESTING)
    get_directory_property(_planck_tests TESTS)
    set_property(TEST ${_planck_tests} APPEND PROPERTY
        ENVIRONMENT BASIS_PATH=${CMAKE_SOURCE_DIR}/basis-sets)
endif()
