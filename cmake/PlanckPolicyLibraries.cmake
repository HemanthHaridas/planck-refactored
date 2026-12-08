# Scientific implementation libraries compiled once per threading policy.
#   serial          no compiler OpenMP, no USE_OPENMP loops
#   openmp          compiler OpenMP and USE_OPENMP loops
#   openmp_runtime  compiler OpenMP with serial loops (the RI CPHF oracle)
#   mpi             USE_MPI striping, plus the openmp policy when OpenMP is on
# Each consumer names the policy its own sources already compile with. A module
# whose sources do not depend on USE_MPI folds mpi into openmp. Without OpenMP,
# every non-MPI policy collapses to serial. Libraries are created on first use, so
# a build only compiles the variants its consumers request.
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
function(planck_link_basis consumer policy)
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
    target_link_libraries(${consumer} planck_basis_${policy})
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
function(planck_link_integrals consumer policy)
    _planck_resolve_policy(policy ${policy} TRUE)
    _planck_rys_roots_library()
    _planck_policy_library(planck_integrals_${policy} ${policy}
        SOURCES
            ${SRC_DIR}/integrals/hgp.cpp
            ${SRC_DIR}/integrals/os.cpp
            ${SRC_DIR}/integrals/rys.cpp
            ${SRC_DIR}/integrals/screening.cpp
            ${SRC_DIR}/integrals/shellpair.cpp
        PUBLIC planck_rys_roots
        PRIVATE planck_boys_loader)
    target_link_libraries(${consumer} planck_integrals_${policy})
endfunction()

# ECP integrals (independent of USE_MPI). Only ecp.cpp includes libecpint, so
# consumers no longer receive its headers.
function(planck_link_ecp consumer policy)
    _planck_resolve_policy(policy ${policy} FALSE)
    _planck_policy_library(planck_ecp_${policy} ${policy}
        SOURCES ${SRC_DIR}/integrals/ecp.cpp
        PRIVATE ecpint planck_elements)
    target_link_libraries(${consumer} planck_ecp_${policy})
endfunction()
