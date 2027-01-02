# Scientific implementation libraries compiled once per threading policy.
#   serial          no compiler OpenMP, no USE_OPENMP loops
#   openmp          compiler OpenMP and USE_OPENMP loops
#   openmp_runtime  compiler OpenMP with serial loops (the RI CPHF oracle)
#   mpi             USE_MPI striping, plus the openmp policy when OpenMP is on
# Each consumer names the policy its own sources already compile with. A module
# whose sources and dependencies ignore USE_MPI folds mpi into openmp. Without
# OpenMP, every non-MPI policy collapses to serial. Libraries are created on first
# use, so a build only compiles the variants its consumers request.
include_guard(GLOBAL)

function(_planck_policy_library library policy)
    cmake_parse_arguments(ARG "" "" "SOURCES;PUBLIC;PRIVATE" ${ARGN})
    if(TARGET ${library})
        return()
    endif()
    add_library(${library} STATIC ${ARG_SOURCES})
    target_include_directories(${library}
        PUBLIC ${SRC_DIR}
        PRIVATE ${PLANCK_CONFIG_INCLUDE_DIR})
    target_compile_features(${library} PUBLIC cxx_std_23)
    target_link_libraries(${library} PUBLIC planck_eigen ${ARG_PUBLIC} PRIVATE ${ARG_PRIVATE})
    if(USE_OPENMP AND OpenMP_CXX_FOUND AND NOT policy STREQUAL "serial")
        # Link-only propagation supplies the runtime without changing a
        # consumer's compile policy. Consumer OpenMP setup remains explicit.
        target_link_libraries(${library} PRIVATE OpenMP::OpenMP_CXX)
        if(NOT policy STREQUAL "openmp_runtime")
            target_compile_definitions(${library} PRIVATE USE_OPENMP)
        endif()
    endif()
    if(policy STREQUAL "mpi")
        target_compile_definitions(${library} PRIVATE USE_MPI)
        target_link_libraries(${library} PUBLIC MPI::MPI_CXX)
    endif()
endfunction()

# Sets <out> to the library policy serving a consumer policy.
function(_planck_resolve_policy out policy mpi_distinct)
    if(NOT policy MATCHES "^(serial|openmp|openmp_runtime|mpi)$")
        message(FATAL_ERROR "Unknown compile policy: ${policy}")
    endif()
    if(policy STREQUAL "mpi" AND NOT mpi_distinct)
        set(policy openmp)
    endif()
    if(NOT policy STREQUAL "mpi" AND NOT (USE_OPENMP AND OpenMP_CXX_FOUND))
        set(policy serial)
    endif()
    set(${out} ${policy} PARENT_SCOPE)
endfunction()

# Basis loading, normalization and spherical transforms (independent of USE_MPI).
function(_planck_basis_library out policy)
    _planck_resolve_policy(policy ${policy} FALSE)
    _planck_policy_library(planck_basis_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/basis/basis.cpp
            ${SRC_DIR}/basis/gaussian.cpp
            ${SRC_DIR}/basis/gbs_parser.cpp
            ${SRC_DIR}/basis/rifit.cpp
            ${SRC_DIR}/basis/spherical.cpp
            ${SRC_DIR}/basis/spherical_recurrence.cpp
        PRIVATE planck_elements)
    set(${out} planck_basis_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_basis consumer policy)
    _planck_basis_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# Rys roots and weights preprocess identically under every policy: one copy.
function(_planck_rys_roots_library)
    if(NOT TARGET planck_rys_roots)
        add_library(planck_rys_roots STATIC ${SRC_DIR}/integrals/rys_roots.cpp)
        target_include_directories(planck_rys_roots PUBLIC ${SRC_DIR})
        target_compile_features(planck_rys_roots PUBLIC cxx_std_23)
        target_link_libraries(planck_rys_roots PUBLIC planck_eigen)
    endif()
endfunction()

function(planck_link_rys_roots consumer)
    _planck_rys_roots_library()
    target_link_libraries(${consumer} planck_rys_roots)
endfunction()

# OS, HGP and Rys engines with shell pairs and screening. HGP and screening call
# each other and Rys calls OS and HGP, so the engines share one archive. USE_MPI
# stripes their conventional ERI builds, so mpi is a distinct policy here.
# Multipole integrals (dipole/quadrupole matrices, their nuclear derivatives and
# moments) lift spherical densities through basis, which calls nothing here.
function(_planck_integrals_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_rys_roots_library()
    _planck_basis_library(basis ${policy})
    _planck_policy_library(planck_integrals_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/integrals/hgp.cpp
            ${SRC_DIR}/integrals/multipole.cpp
            ${SRC_DIR}/integrals/os.cpp
            ${SRC_DIR}/integrals/rys.cpp
            ${SRC_DIR}/integrals/screening.cpp
            ${SRC_DIR}/integrals/shellpair.cpp
        PUBLIC planck_rys_roots
        PRIVATE planck_boys_loader ${basis})
    set(${out} planck_integrals_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_integrals consumer policy)
    _planck_integrals_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# ECP integrals (independent of USE_MPI). Only ecp.cpp includes libecpint, so
# consumers no longer receive its headers.
function(_planck_ecp_library out policy)
    _planck_resolve_policy(policy ${policy} FALSE)
    _planck_policy_library(planck_ecp_${policy} ${policy}
        SOURCES ${SRC_DIR}/integrals/ecp.cpp
        PRIVATE ecpint planck_elements)
    set(${out} planck_ecp_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_ecp consumer policy)
    _planck_ecp_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# RI 3c/2c integrals, fits and derivatives. USE_MPI splits their builds across
# ranks (base/mpi_env.h), so mpi is distinct. The loops are unguarded
# #pragma omp: compiler OpenMP changes the object although USE_OPENMP is unread,
# so openmp_runtime keeps its own library and its consumer one basis variant.
function(_planck_ri_eri_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_basis_library(basis ${policy})
    _planck_policy_library(planck_ri_eri_${policy} ${policy}
        SOURCES ${SRC_DIR}/post_hf/ri/ri_eri.cpp
        PUBLIC ${basis}
        PRIVATE planck_boys_loader)
    set(${out} planck_ri_eri_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_ri_eri consumer policy)
    _planck_ri_eri_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# AO->MO integral transforms (post_hf/integrals.cpp). The source ignores USE_MPI,
# but it calls the engines and RI, whose MPI variants are distinct, so it follows
# them: an MPI consumer must reach only the MPI engines and MPI RI.
function(_planck_transforms_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_integrals_library(integrals ${policy})
    _planck_ri_eri_library(ri ${policy})
    _planck_basis_library(basis ${policy})
    _planck_policy_library(planck_transforms_${policy} ${policy}
        SOURCES ${SRC_DIR}/post_hf/integrals.cpp
        PUBLIC ${integrals} ${ri} ${basis})
    set(${out} planck_transforms_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_transforms consumer policy)
    _planck_transforms_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# C-PCM (solvation/pcm.cpp): cavity, reaction field and their gradients. It
# ignores USE_MPI but calls the engines, so it follows them.
function(_planck_solvation_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_integrals_library(integrals ${policy})
    _planck_basis_library(basis ${policy})
    _planck_policy_library(planck_solvation_${policy} ${policy}
        SOURCES ${SRC_DIR}/solvation/pcm.cpp
        PUBLIC ${integrals} ${basis}
        PRIVATE planck_elements)
    set(${out} planck_solvation_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_solvation consumer policy)
    _planck_solvation_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# Gradient primitives (gradient/gradient.cpp): one-electron, ERI-derivative and
# PCM gradient terms and the SCF/KS gradients built from them. USE_MPI reaches
# it through integrals/base.h, so mpi is distinct here in its own right.
function(_planck_gradient_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_solvation_library(solvation ${policy})
    _planck_integrals_library(integrals ${policy})
    _planck_ri_eri_library(ri ${policy})
    _planck_ecp_library(ecp ${policy})
    _planck_basis_library(basis ${policy})
    _planck_policy_library(planck_gradient_${policy} ${policy}
        SOURCES ${SRC_DIR}/gradient/gradient.cpp
        PUBLIC ${solvation} ${integrals} ${ri} ${ecp} ${basis} planck_rys_roots
        PRIVATE planck_boys_loader)
    set(${out} planck_gradient_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_gradient consumer policy)
    _planck_gradient_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# Point-group detection, vibrational symmetry, ERI-orbit tables and Fock
# symmetrization: no engine calls and identical under every policy, so one copy.
# libmsym is public because symmetry.h and wrapper.h expose its types.
function(_planck_symmetry_library)
    if(NOT TARGET planck_symmetry)
        add_library(planck_symmetry STATIC
            ${SRC_DIR}/symmetry/fock_symmetrization.cpp
            ${SRC_DIR}/symmetry/integral_symmetry.cpp
            ${SRC_DIR}/symmetry/symmetry.cpp
            ${SRC_DIR}/symmetry/vibrational_symmetry.cpp)
        target_include_directories(planck_symmetry PUBLIC ${SRC_DIR})
        target_compile_features(planck_symmetry PUBLIC cxx_std_23)
        target_link_libraries(planck_symmetry PUBLIC planck_eigen planck_msym)
    endif()
endfunction()

# Input parsing, checkpoints and the FCIDUMP writer: no engine, libxc or MPI
# calls and identical under every policy, so one copy. Front ends that link libxc
# pass its name lookup to parse_input; fcidump receives its MO integrals from the
# caller.
function(_planck_io_library)
    if(NOT TARGET planck_io)
        add_library(planck_io STATIC
            ${SRC_DIR}/io/checkpoint.cpp
            ${SRC_DIR}/io/fcidump.cpp
            ${SRC_DIR}/io/io.cpp)
        target_include_directories(planck_io PUBLIC ${SRC_DIR})
        target_compile_features(planck_io PUBLIC cxx_std_23)
        target_link_libraries(planck_io PUBLIC planck_eigen planck_elements)
    endif()
endfunction()

function(planck_link_io consumer)
    _planck_io_library()
    target_link_libraries(${consumer} planck_io)
endfunction()

function(planck_link_symmetry consumer)
    _planck_symmetry_library()
    target_link_libraries(${consumer} planck_symmetry)
endfunction()

# Group operations, MO symmetry and the symmetry-adapted Fock builds call the
# engines, so they follow the consumer's engine policy: an MPI consumer must reach
# only the MPI engines, although these sources themselves ignore USE_MPI.
function(_planck_symmetry_integrals_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_symmetry_library()
    _planck_integrals_library(integrals ${policy})
    _planck_basis_library(basis ${policy})
    _planck_policy_library(planck_symmetry_integrals_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/symmetry/group_operations.cpp
            ${SRC_DIR}/symmetry/hgp_symm.cpp
            ${SRC_DIR}/symmetry/mo_symmetry.cpp
            ${SRC_DIR}/symmetry/os_symm.cpp
            ${SRC_DIR}/symmetry/rys_symm.cpp
        PUBLIC planck_symmetry ${integrals} ${basis} planck_msym)
    set(${out} planck_symmetry_integrals_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_symmetry_integrals consumer policy)
    _planck_symmetry_integrals_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# The SOSCF/CASSCF augmented-Hessian solver, orbital rotation and ROHF
# semicanonicalization: Eigen only, no #pragma omp, identical under every
# policy, so one copy.
function(_planck_scf_solvers_library)
    if(NOT TARGET planck_scf_solvers)
        add_library(planck_scf_solvers STATIC
            ${SRC_DIR}/scf/aug_hessian.cpp
            ${SRC_DIR}/scf/orbital_rotation.cpp
            ${SRC_DIR}/scf/semicanonical.cpp)
        target_include_directories(planck_scf_solvers PUBLIC ${SRC_DIR})
        target_compile_features(planck_scf_solvers PUBLIC cxx_std_23)
        target_link_libraries(planck_scf_solvers PUBLIC planck_eigen)
    endif()
endfunction()

function(planck_link_scf_solvers consumer)
    _planck_scf_solvers_library()
    target_link_libraries(${consumer} planck_scf_solvers)
endfunction()

# The operators the SCF loop and the response code build on: the
# geometry-derived one-electron working state, the two-electron Fock builds for
# given densities, and the orbital Hessian built on them. They call the engines,
# so they follow them; none calls the SCF loop.
function(_planck_scf_operators_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_symmetry_library()
    _planck_integrals_library(integrals ${policy})
    _planck_ri_eri_library(ri ${policy})
    _planck_ecp_library(ecp ${policy})
    _planck_basis_library(basis ${policy})
    _planck_policy_library(planck_scf_operators_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/post_hf/orbital_hessian.cpp
            ${SRC_DIR}/scf/fock_build.cpp
            ${SRC_DIR}/scf/working_state.cpp
        PUBLIC ${integrals} ${ri} ${ecp} ${basis} planck_symmetry)
    set(${out} planck_scf_operators_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_scf_operators consumer policy)
    _planck_scf_operators_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# The RHF/UHF/ROHF loops, SAD guess, stability analysis and checkpoint
# projection. USE_MPI reaches scf.cpp through base/mpi_env.h, and the engines it
# calls are MPI-distinct, so mpi is distinct.
function(_planck_scf_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_scf_solvers_library()
    _planck_scf_operators_library(operators ${policy})
    _planck_symmetry_integrals_library(symmetry_integrals ${policy})
    _planck_transforms_library(transforms ${policy})
    _planck_solvation_library(solvation ${policy})
    _planck_integrals_library(integrals ${policy})
    _planck_ri_eri_library(ri ${policy})
    _planck_ecp_library(ecp ${policy})
    _planck_basis_library(basis ${policy})
    _planck_io_library()
    _planck_policy_library(planck_scf_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/scf/capabilities.cpp
            ${SRC_DIR}/scf/checkpoint_projection.cpp
            ${SRC_DIR}/scf/sad.cpp
            ${SRC_DIR}/scf/scf.cpp
            ${SRC_DIR}/scf/stability.cpp
        PUBLIC ${operators} planck_scf_solvers ${symmetry_integrals} ${transforms}
            ${solvation} ${integrals} ${ri} ${ecp} ${basis} planck_io
        PRIVATE planck_elements)
    set(${out} planck_scf_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_scf consumer policy)
    _planck_scf_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# Mulliken and Lowdin populations and Mayer bond orders: Eigen only, no
# #pragma omp, identical under every policy, so one copy.
function(_planck_populations_library)
    if(NOT TARGET planck_populations)
        add_library(planck_populations STATIC
            ${SRC_DIR}/populations/bond-order.cpp
            ${SRC_DIR}/populations/lodwin.cpp
            ${SRC_DIR}/populations/mulliken.cpp)
        target_include_directories(planck_populations PUBLIC ${SRC_DIR})
        target_compile_features(planck_populations PUBLIC cxx_std_23)
        target_link_libraries(planck_populations PUBLIC planck_eigen)
    endif()
endfunction()

function(planck_link_populations consumer)
    _planck_populations_library()
    target_link_libraries(${consumer} planck_populations)
endfunction()

# Electrostatic potential, its grids and fitted charges. It calls the engines,
# so it follows them; it reaches no SCF code, which keeps planck-esp-points small.
function(_planck_esp_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_integrals_library(integrals ${policy})
    _planck_basis_library(basis ${policy})
    _planck_policy_library(planck_esp_${policy} ${policy}
        SOURCES ${SRC_DIR}/populations/esp.cpp
        PUBLIC ${integrals} ${basis}
        PRIVATE planck_elements)
    set(${out} planck_esp_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_esp consumer policy)
    _planck_esp_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# Static and dynamic polarizability and the response solvers built on the
# orbital Hessian, which follows the engines.
function(_planck_polarizability_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_scf_operators_library(operators ${policy})
    _planck_integrals_library(integrals ${policy})
    _planck_basis_library(basis ${policy})
    _planck_policy_library(planck_polarizability_${policy} ${policy}
        SOURCES ${SRC_DIR}/populations/polarizability.cpp
        PUBLIC ${operators} ${integrals} ${basis})
    set(${out} planck_polarizability_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_polarizability consumer policy)
    _planck_polarizability_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# Boys-Bernardi counterpoise: builds the five fragments and reports. Each driver
# passes its own single point, so this calls no engine and is one copy.
function(_planck_bsse_library)
    if(NOT TARGET planck_bsse)
        add_library(planck_bsse STATIC ${SRC_DIR}/bsse/counterpoise.cpp)
        target_include_directories(planck_bsse PUBLIC ${SRC_DIR})
        target_compile_features(planck_bsse PUBLIC cxx_std_23)
        target_link_libraries(planck_bsse PUBLIC planck_eigen)
    endif()
endfunction()

function(planck_link_bsse consumer)
    _planck_bsse_library()
    target_link_libraries(${consumer} planck_bsse)
endfunction()

# Packed MP2 T2 amplitude storage: Eigen only, no #pragma omp, identical under
# every policy, so one copy. Two DH tests link it without the rest of MP2.
function(_planck_mp2_t2_storage_library)
    if(NOT TARGET planck_mp2_t2_storage)
        add_library(planck_mp2_t2_storage STATIC ${SRC_DIR}/post_hf/mp2_t2_storage.cpp)
        target_include_directories(planck_mp2_t2_storage PUBLIC ${SRC_DIR})
        target_compile_features(planck_mp2_t2_storage PUBLIC cxx_std_23)
        target_link_libraries(planck_mp2_t2_storage PUBLIC planck_eigen)
    endif()
endfunction()

function(planck_link_mp2_t2_storage consumer)
    _planck_mp2_t2_storage_library()
    target_link_libraries(${consumer} planck_mp2_t2_storage)
endfunction()

# RMP2/UMP2/ROMP2 energies, their gradients and the RHF/UHF CPHF solvers. They
# call the transforms, RI, the gradient primitives and the SCF operators, which
# follow the engines, so MP2 follows them too; it calls no SCF loop.
function(_planck_mp2_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_mp2_t2_storage_library()
    _planck_scf_solvers_library()
    _planck_scf_operators_library(operators ${policy})
    _planck_gradient_library(gradient ${policy})
    _planck_transforms_library(transforms ${policy})
    _planck_integrals_library(integrals ${policy})
    _planck_ri_eri_library(ri ${policy})
    _planck_basis_library(basis ${policy})
    _planck_policy_library(planck_mp2_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/post_hf/mp2.cpp
            ${SRC_DIR}/post_hf/mp2_gradient.cpp
            ${SRC_DIR}/post_hf/mp2_internal.cpp
            ${SRC_DIR}/post_hf/mp2_rmp2.cpp
            ${SRC_DIR}/post_hf/mp2_ump2.cpp
            ${SRC_DIR}/post_hf/rhf_response.cpp
            ${SRC_DIR}/post_hf/uhf_response.cpp
        PUBLIC planck_mp2_t2_storage planck_scf_solvers ${operators} ${gradient} ${transforms}
            ${integrals} ${ri} ${basis} planck_rys_roots
        PRIVATE planck_boys_loader)
    set(${out} planck_mp2_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_mp2 consumer policy)
    _planck_mp2_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# Geometry optimization (L-BFGS, IC-BFGS and internal coordinates) and the
# semi-numerical and analytic Hessians. They run the SCF loops, MP2 and the
# gradient primitives, and both Hessians read USE_MPI, so mpi is distinct.
# Internal coordinates call nothing but stay here: two compiles, no module.
function(_planck_opt_freq_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_scf_library(scf ${policy})
    _planck_mp2_library(mp2 ${policy})
    _planck_polarizability_library(polarizability ${policy})
    _planck_scf_operators_library(operators ${policy})
    _planck_gradient_library(gradient ${policy})
    _planck_solvation_library(solvation ${policy})
    _planck_integrals_library(integrals ${policy})
    _planck_ri_eri_library(ri ${policy})
    _planck_ecp_library(ecp ${policy})
    _planck_basis_library(basis ${policy})
    _planck_symmetry_library()
    _planck_policy_library(planck_opt_freq_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/freq/analytic_hessian.cpp
            ${SRC_DIR}/freq/hessian.cpp
            ${SRC_DIR}/opt/geomopt.cpp
            ${SRC_DIR}/opt/intcoords.cpp
            ${SRC_DIR}/opt/irc.cpp
        PUBLIC ${scf} ${mp2} ${polarizability} ${operators} ${gradient} ${solvation}
            ${integrals} ${ri} ${ecp} ${basis} planck_symmetry)
    set(${out} planck_opt_freq_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_opt_freq consumer policy)
    _planck_opt_freq_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# Packed-response helpers, the response eigensolver, the UKS PT2 gradient algebra
# and the UKS level shift:
# Eigen only, no #pragma omp, identical under every policy, so one copy. Four
# serial tests link it without the XC grid.
function(_planck_dft_support_library)
    if(NOT TARGET planck_dft_support)
        add_library(planck_dft_support STATIC
            ${SRC_DIR}/dft/response_eigensolver.cpp
            ${SRC_DIR}/dft/response_packing.cpp
            ${SRC_DIR}/dft/udh_pt2_gradient.cpp
            ${SRC_DIR}/dft/uks_level_shift.cpp)
        target_include_directories(planck_dft_support PUBLIC ${SRC_DIR})
        target_compile_features(planck_dft_support PUBLIC cxx_std_23)
        target_link_libraries(planck_dft_support PUBLIC planck_eigen)
    endif()
endfunction()

function(planck_link_dft_support consumer)
    _planck_dft_support_library()
    target_link_libraries(${consumer} planck_dft_support)
endfunction()

# XC on the grid: densities, the XC matrix and kernel, the KS potential, the XC
# nuclear gradient and the UKS DH XC/density pieces. They call no engine and
# ignore USE_MPI, so mpi folds into openmp. libxc is public: wrapper.h exposes it.
function(_planck_dft_xc_library out policy)
    _planck_resolve_policy(policy ${policy} FALSE)
    _planck_dft_support_library()
    _planck_policy_library(planck_dft_xc_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/dft/analytic_hessian.cpp
            ${SRC_DIR}/dft/dft_gradient.cpp
            ${SRC_DIR}/dft/ks_matrix.cpp
            ${SRC_DIR}/dft/udh_relaxed_density.cpp
            ${SRC_DIR}/dft/udh_two_particle_density.cpp
            ${SRC_DIR}/dft/udh_xc_ii.cpp
            ${SRC_DIR}/dft/udh_xc_ii_gga.cpp
            ${SRC_DIR}/dft/vv10_kernel.cpp
            ${SRC_DIR}/dft/xc_grid.cpp
        PUBLIC planck_xc planck_dft_support)
    set(${out} planck_dft_xc_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_dft_xc consumer policy)
    _planck_dft_xc_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# The KS potential and the pieces that build J/K: the RKS DH PT2 gradient and
# the DH derivative integrals, the KS orbital Hessian, and the UKS DH gradient
# with its response, Z-vector and orbital terms. The KS potential slices the
# grid and reduces under USE_MPI, and the rest call the engines and RI, so mpi
# is distinct. The gradient library brings libecpint (the one-electron
# derivatives). The DH PT2 gradient reads the canonical T2 tiles and embeds them
# for frozen-core PT2 (planck_mp2_t2_storage).
function(_planck_dft_core_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_mp2_t2_storage_library()
    _planck_dft_xc_library(xc ${policy})
    _planck_integrals_library(integrals ${policy})
    _planck_ri_eri_library(ri ${policy})
    _planck_basis_library(basis ${policy})
    _planck_gradient_library(gradient ${policy})
    _planck_transforms_library(transforms ${policy})
    _planck_policy_library(planck_dft_core_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/dft/dh_integrals.cpp
            ${SRC_DIR}/dft/dh_pt2_gradient.cpp
            ${SRC_DIR}/dft/ks_orbital_hessian.cpp
            ${SRC_DIR}/dft/ks_potential.cpp
            ${SRC_DIR}/dft/udh_driver.cpp
            ${SRC_DIR}/dft/udh_ks_response.cpp
            ${SRC_DIR}/dft/udh_overlap_density.cpp
            ${SRC_DIR}/dft/udh_pt2_orbital.cpp
            ${SRC_DIR}/dft/udh_zvector.cpp
        PUBLIC ${xc} planck_dft_support planck_mp2_t2_storage ${gradient} ${transforms} ${integrals} ${ri} ${basis})
    set(${out} planck_dft_core_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_dft_core consumer policy)
    _planck_dft_core_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# The prepared system (A3 S2): symmetry, basis, checkpoint restart, the SAO
# basis, grids, PCM and the initial KS guess for one geometry, and the KS SCF
# (A3 S3) that converges it, and response on the converged state (A3 S5:
# TDDFT, KS stability, the CPKS polarizability). It runs the HF
# SCF's guess, SAD and geometry transition and reaches libmsym through symmetry
# detection, so it sits above the core, whose oracle tests see neither. It reads
# no USE_MPI itself but calls the MPI-distinct engines, so mpi is distinct.
function(_planck_dft_scf_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_dft_core_library(core ${policy})
    _planck_scf_library(scf ${policy})
    _planck_symmetry_integrals_library(symmetry_integrals ${policy})
    _planck_solvation_library(solvation ${policy})
    _planck_polarizability_library(polarizability ${policy})
    _planck_io_library()
    _planck_symmetry_library()
    _planck_policy_library(planck_dft_scf_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/dft/ks_response.cpp
            ${SRC_DIR}/dft/ks_scf.cpp
            ${SRC_DIR}/dft/prepared_system.cpp
            ${SRC_DIR}/dft/tddft.cpp
        PUBLIC ${core} ${scf} ${symmetry_integrals} ${solvation} ${polarizability} planck_io planck_symmetry)
    set(${out} planck_dft_scf_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_dft_scf consumer policy)
    _planck_dft_scf_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# The KS workflow (DFT::Driver::run), the KS evaluator (A3 S4), the
# capability checks (A3 S6), reporting (A3 S7) and dispersion.
# The drivers read USE_MPI and call the SCF loops, MP2, bsse and the property
# code, so mpi is distinct. Dispersion keeps D3/D4 out of the core; oracle tests
# link the core, never this library.
function(_planck_dft_workflow_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_dft_scf_library(dft_scf ${policy})
    _planck_dft_core_library(core ${policy})
    _planck_dft_xc_library(xc ${policy})
    _planck_opt_freq_library(opt_freq ${policy})
    _planck_mp2_library(mp2 ${policy})
    _planck_bsse_library()
    _planck_esp_library(esp ${policy})
    _planck_polarizability_library(polarizability ${policy})
    _planck_scf_library(scf ${policy})
    _planck_scf_operators_library(operators ${policy})
    _planck_scf_solvers_library()
    _planck_gradient_library(gradient ${policy})
    _planck_transforms_library(transforms ${policy})
    _planck_solvation_library(solvation ${policy})
    _planck_symmetry_integrals_library(symmetry_integrals ${policy})
    _planck_integrals_library(integrals ${policy})
    _planck_ri_eri_library(ri ${policy})
    _planck_ecp_library(ecp ${policy})
    _planck_basis_library(basis ${policy})
    _planck_io_library()
    _planck_policy_library(planck_dft_workflow_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/dft/capabilities.cpp
            ${SRC_DIR}/dft/dispersion.cpp
            ${SRC_DIR}/dft/driver.cpp
            ${SRC_DIR}/dft/ks_evaluator.cpp
            ${SRC_DIR}/dft/report.cpp
        PUBLIC ${dft_scf} ${core} ${xc} planck_dft_support ${opt_freq} ${mp2} planck_bsse ${esp} ${polarizability}
            ${scf} ${operators} planck_scf_solvers ${gradient} ${transforms} ${solvation}
            ${symmetry_integrals} ${integrals} ${ri} ${ecp} ${basis} planck_io planck_symmetry
        PRIVATE planck_dispersion planck_elements)
    set(${out} planck_dft_workflow_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_dft_workflow consumer policy)
    _planck_dft_workflow_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# CC tensors, amplitudes, DIIS, the arbitrary-order solver and runtime, the
# amplitude checkpoint and the optimized RCCSDT entry: they call nothing outside
# CC, contain no #pragma omp and ignore the CC feature definitions, so one copy.
# The generated kernels call it and nothing else of the hand-written CC code.
function(_planck_cc_core_library)
    if(NOT TARGET planck_cc_core)
        add_library(planck_cc_core STATIC
            ${SRC_DIR}/post_hf/cc/amplitudes.cpp
            ${SRC_DIR}/post_hf/cc/cc_amplitude_checkpoint.cpp
            ${SRC_DIR}/post_hf/cc/common.cpp
            ${SRC_DIR}/post_hf/cc/diis.cpp
            ${SRC_DIR}/post_hf/cc/generated_arbitrary_runtime.cpp
            ${SRC_DIR}/post_hf/cc/solver_arbitrary.cpp
            ${SRC_DIR}/post_hf/cc/tensor_optimized.cpp)
        target_include_directories(planck_cc_core PUBLIC ${SRC_DIR})
        target_compile_features(planck_cc_core PUBLIC cxx_std_23)
        target_link_libraries(planck_cc_core PUBLIC planck_eigen)
    endif()
endfunction()

function(planck_link_cc_core consumer)
    _planck_cc_core_library()
    target_link_libraries(${consumer} planck_cc_core)
endfunction()

# The MO and spin-blocked integral caches and the generated-solver preparation.
# Their sources ignore USE_MPI and the CC feature definitions, but they call the
# transforms, so they follow them. The CC drivers (ccsd, ccsd_t, ccsdt,
# determinant_space, the generated kernel registry, rccgen, uccgen,
# tensor_backend) stay compiled by hartree-fock and planck-mpi: each already
# compiles once per front end, and three read the CC feature definitions.
function(_planck_cc_blocks_library out policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_cc_core_library()
    _planck_transforms_library(transforms ${policy})
    _planck_policy_library(planck_cc_blocks_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/post_hf/cc/generated_arbitrary_prepare.cpp
            ${SRC_DIR}/post_hf/cc/mo_blocks.cpp
            ${SRC_DIR}/post_hf/cc/tensor_backend_state.cpp
            ${SRC_DIR}/post_hf/cc/ucc_blocks.cpp
        PUBLIC planck_cc_core ${transforms})
    set(${out} planck_cc_blocks_${policy} PARENT_SCOPE)
endfunction()

function(planck_link_cc_blocks consumer policy)
    _planck_cc_blocks_library(library ${policy})
    target_link_libraries(${consumer} ${library})
endfunction()

# Modules with one copy for every policy (their builders take no policy).
set(_PLANCK_POLICY_FREE_MODULES
    rys_roots symmetry io scf_solvers populations bsse mp2_t2_storage dft_support cc_core)

# planck_consumer(<target> <policy> <module>...)
# Compiles <target> with <policy> (openmp: compiler OpenMP and USE_OPENMP;
# openmp_runtime: compiler OpenMP only; mpi: the openmp policy, with USE_MPI and
# MPI left to the target, which finds MPI later) and links each module's library
# at that policy. List only modules no other listed module reaches: a reached one
# is linked twice ("ignoring duplicate libraries"). Every library exports
# SRC_DIR, so the target needs no include of it.
function(planck_consumer consumer policy)
    foreach(module IN LISTS ARGN)
        if(module IN_LIST _PLANCK_POLICY_FREE_MODULES)
            cmake_language(CALL _planck_${module}_library)
            target_link_libraries(${consumer} planck_${module})
        else()
            cmake_language(CALL _planck_${module}_library library ${policy})
            target_link_libraries(${consumer} ${library})
        endif()
    endforeach()
    if(USE_OPENMP AND OpenMP_CXX_FOUND AND NOT policy STREQUAL "serial")
        target_link_libraries(${consumer} OpenMP::OpenMP_CXX)
        if(NOT policy STREQUAL "openmp_runtime")
            target_compile_definitions(${consumer} PRIVATE USE_OPENMP)
        endif()
    endif()
endfunction()
