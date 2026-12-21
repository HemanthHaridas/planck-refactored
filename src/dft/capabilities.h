#ifndef DFT_CAPABILITIES_H
#define DFT_CAPABILITIES_H

#include <expected>
#include <string>

#include "base/types.h"
#include "functionals.h"
#include "prepared_system.h"

// Capabilities (A3 S6, docs/DRIVER_SERVICES_SCOPE.md): resolve the functionals
// and refuse, by name, any combination a KS workflow does not support. Each
// check returns the refusal message; none computes anything.
namespace DFT::Driver
{

    // Resolve the exchange and correlation ids (written back to the
    // calculator), build the libxc handles for the reference's spin, log the
    // hybrid / range-separation / PT2 coefficients, and refuse non-erf
    // screened exchange.
    std::expected<InitializedFunctionals, std::string> initialize_functionals(
        HartreeFock::Calculator &calculator);

    // Whether the functional supports the requested workflow and options (the
    // table in capabilities.cpp), and the preconditions of its gradients.
    std::expected<void, std::string> validate_functional_support(
        const HartreeFock::Calculator &calculator,
        const InitializedFunctionals &functionals, const Options &options);

} // namespace DFT::Driver

#endif // DFT_CAPABILITIES_H
