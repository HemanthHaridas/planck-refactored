# Cycle-free lookup implementation shared by scientific front ends and tests.
# These sources use neither Eigen nor the MPI/OpenMP/CC compile-time variants.
# Keep this include before directory-wide scientific link settings so these
# libraries own only their actual dependencies during the staged A1 migration.
include_guard(GLOBAL)

add_library(planck_elements STATIC
    ${SRC_DIR}/lookup/elements.cpp
)
target_include_directories(planck_elements PUBLIC ${SRC_DIR})
target_compile_features(planck_elements PUBLIC cxx_std_23)

add_library(planck_boys_loader STATIC
    ${SRC_DIR}/lookup/loader/cache.cpp
    ${SRC_DIR}/lookup/loader/decrypt.cpp
    ${SRC_DIR}/lookup/loader/fetch.cpp
    ${SRC_DIR}/lookup/loader/license.cpp
    ${SRC_DIR}/lookup/loader/memory_load.cpp
    ${SRC_DIR}/lookup/loader/orchestrator.cpp
    ${SRC_DIR}/lookup/loader/signing_key.cpp
)
target_include_directories(planck_boys_loader
    PUBLIC ${SRC_DIR}
    PRIVATE ${PLANCK_CONFIG_INCLUDE_DIR}
)
target_compile_features(planck_boys_loader PUBLIC cxx_std_23)
target_link_libraries(planck_boys_loader PRIVATE OpenSSL::Crypto ${CMAKE_DL_LIBS})

# Integral/basis consumers need both APIs. Element-only and resource-verification
# tools can select the narrower static library; archive extraction keeps unused
# loader code out of their executables.
add_library(planck_lookup INTERFACE)
target_link_libraries(planck_lookup INTERFACE planck_elements planck_boys_loader)
