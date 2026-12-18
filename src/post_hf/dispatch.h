#ifndef POSTHF_DISPATCH_H
#define POSTHF_DISPATCH_H

#include <expected>
#include <string>
#include <vector>

#include "base/types.h"

// Post-HF dispatch (A3 H3, docs/DRIVER_SERVICES_SCOPE.md). It calls the CC,
// CASSCF and CI drivers, so it is compiled with them by the executables.
namespace HartreeFock::Correlation
{
    // Run the requested method on the converged SCF, report its energy and
    // update the checkpoint. Returns the process exit code: EXIT_FAILURE after
    // logging why; EXIT_SUCCESS at once when no method is requested.
    std::expected<int, std::string> run_post_hf(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shellpairs);
} // namespace HartreeFock::Correlation

#endif // POSTHF_DISPATCH_H
