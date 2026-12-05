# Consume supported legacy cache values, but never silently repair a defective
# configuration. Run before project() so rejection needs no compiler/downloads.
if(DEFINED PLANCK_CC_SPIN_ADAPT AND NOT PLANCK_CC_SPIN_ADAPT)
    message(FATAL_ERROR
        "PLANCK_CC_SPIN_ADAPT=OFF is retired because it produces incorrect RCC kernels. Remove the option or set it to ON; RCC is always spin-adapted.")
endif()
if(DEFINED PLANCK_CC_DRESSING AND NOT PLANCK_CC_DRESSING STREQUAL "derived")
    message(FATAL_ERROR
        "PLANCK_CC_DRESSING='${PLANCK_CC_DRESSING}' is retired. Remove the option or set it to derived. Use PLANCK_CC_DRESS_OPERATORS=ON/OFF to enable/disable derived dressing.")
endif()
unset(PLANCK_CC_SPIN_ADAPT CACHE)
unset(PLANCK_CC_DRESSING CACHE)
