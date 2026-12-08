# Basis implementations have no workflow/MPI dependencies, but spherical
# transforms have distinct serial and OpenMP-loop implementations. Preserve the
# compiler-OpenMP/serial-loop combination used by the RI CPHF oracle as well.
include_guard(GLOBAL)

function(planck_link_basis consumer policy)
    if(NOT policy MATCHES "^(serial|openmp|openmp_runtime)$")
        message(FATAL_ERROR "Unknown basis compile policy: ${policy}")
    endif()
    if(NOT (USE_OPENMP AND OpenMP_CXX_FOUND))
        set(policy serial)
    endif()
    set(library planck_basis_${policy})
    if(NOT TARGET ${library})
        add_library(${library} STATIC
            ${SRC_DIR}/basis/basis.cpp
            ${SRC_DIR}/basis/gaussian.cpp
            ${SRC_DIR}/basis/gbs_parser.cpp
            ${SRC_DIR}/basis/rifit.cpp
            ${SRC_DIR}/basis/spherical.cpp
            ${SRC_DIR}/basis/spherical_recurrence.cpp
        )
        target_include_directories(${library}
            PUBLIC ${SRC_DIR}
            PRIVATE ${PLANCK_CONFIG_INCLUDE_DIR})
        target_compile_features(${library} PUBLIC cxx_std_23)
        target_link_libraries(${library} PUBLIC planck_eigen PRIVATE planck_elements)
        if(NOT policy STREQUAL "serial")
            # Link-only propagation supplies the runtime without changing a
            # consumer's compile policy. Consumer OpenMP setup remains explicit.
            target_link_libraries(${library} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        if(policy STREQUAL "openmp")
            target_compile_definitions(${library} PRIVATE USE_OPENMP)
        endif()
    endif()
    # Executable declarations currently use the plain link signature.
    target_link_libraries(${consumer} ${library})
endfunction()
