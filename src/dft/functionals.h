#ifndef DFT_FUNCTIONALS_H
#define DFT_FUNCTIONALS_H

#include "base/wrapper.h"

namespace DFT::Driver
{

    // The resolved exchange and correlation functionals and what each workflow
    // reads of them. Built by initialize_functionals in driver.cpp; read by the
    // KS evaluator, response and the capability checks (A3 S4).
    struct InitializedFunctionals
    {
        DFT::XC::Functional exchange;
        DFT::XC::Functional correlation;
        double implemented_exact_exchange_coefficient = 0.0;
        double perturbative_correlation_coefficient = 0.0;
        bool has_range_separation = false;
        bool has_double_hybrid_pt2 = false;
        bool has_meta_gga = false;
        bool has_vv10 = false;
    };

} // namespace DFT::Driver

#endif // DFT_FUNCTIONALS_H
