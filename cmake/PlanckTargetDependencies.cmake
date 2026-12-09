# Usage requirements for external libraries. Consumers opt into the interfaces
# they use; declaring an unrelated target must not pull in scientific packages.
include_guard(GLOBAL)

add_library(planck_eigen INTERFACE)
target_include_directories(planck_eigen INTERFACE ${eigen_SOURCE_DIR})
# Planck owns the outer OpenMP regions; Eigen must not nest its own thread pool.
target_compile_definitions(planck_eigen INTERFACE EIGEN_DONT_PARALLELIZE)
if(PLANCK_EIGEN_BLAS)
    target_compile_definitions(planck_eigen INTERFACE EIGEN_USE_BLAS)
    target_link_libraries(planck_eigen INTERFACE BLAS::BLAS)
endif()

# ExternalProject installs these headers at build time. Create the include roots
# for CMake's imported-target validation on a fresh build; dependencies below
# order the real installation before compilation of any consumer.
file(MAKE_DIRECTORY "${MSYM_INSTALL_DIR}/include" "${LIBXC_INSTALL_DIR}/include")
add_library(planck_msym STATIC IMPORTED GLOBAL)
set_target_properties(planck_msym PROPERTIES
    IMPORTED_LOCATION "${MSYM_INSTALL_DIR}/lib/libmsym.a"
    INTERFACE_INCLUDE_DIRECTORIES "${MSYM_INSTALL_DIR}/include"
    IMPORTED_NO_SYSTEM TRUE)
add_dependencies(planck_msym libmsym)

add_library(planck_xc STATIC IMPORTED GLOBAL)
set_target_properties(planck_xc PROPERTIES
    IMPORTED_LOCATION "${LIBXC_INSTALL_DIR}/lib/libxc.a"
    INTERFACE_INCLUDE_DIRECTORIES "${LIBXC_INSTALL_DIR}/include"
    IMPORTED_NO_SYSTEM TRUE)
add_dependencies(planck_xc libxc)

# Only implementations of dispersion (and their startup version reports) use
# these libraries. dftd4 owns multicharge, which requires mctc-lib and LAPACK;
# never flatten that archive dependency order into executable link lists.
add_library(planck_dispersion INTERFACE)
if(PLANCK_WITH_DFTD3)
    target_link_libraries(planck_dispersion INTERFACE dftd3)
endif()
if(PLANCK_WITH_DFTD4)
    target_link_libraries(planck_dispersion INTERFACE dftd4)
endif()

function(planck_check_dependency_scope)
    get_directory_property(_directory_links LINK_LIBRARIES)
    if(_directory_links)
        message(FATAL_ERROR
            "Directory-wide link dependencies are forbidden; declare target usage requirements: ${_directory_links}")
    endif()
endfunction()
