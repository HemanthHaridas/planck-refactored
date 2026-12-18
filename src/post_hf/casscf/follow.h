#ifndef HF_POSTHF_CASSCF_FOLLOW_H
#define HF_POSTHF_CASSCF_FOLLOW_H

#include <expected>
#include <string>

#include "freq/hessian.h"
#include "opt/geomopt.h"

// CASSCF across geometries (docs/CASSCF_GRADIENTS_SCOPE.md step 2). CASSCF has
// several solutions, and a moved molecule can converge to another one. Each
// geometry therefore starts from the orbitals of a known solution, and the run
// stops when the result is not the same solution. The runners plug into the
// optimizers and the semi-numerical Hessian, which live below CASSCF.
namespace HartreeFock::Correlation
{
    // For an optimization: each geometry follows the last one evaluated.
    // Requires a converged state-specific CASSCF in `calc`.
    std::expected<HartreeFock::Opt::GradientRunner, std::string> casscf_gradient_runner(
        const HartreeFock::Calculator &calc);

    // Semi-numerical Hessian: every displacement follows the reference geometry,
    // never another displacement. Every atom is displaced, because a CASSCF
    // solution may have less symmetry than the nuclei.
    std::expected<HartreeFock::Freq::HessianResult, std::string> compute_casscf_hessian(
        HartreeFock::Calculator &calc);
} // namespace HartreeFock::Correlation

#endif // HF_POSTHF_CASSCF_FOLLOW_H
