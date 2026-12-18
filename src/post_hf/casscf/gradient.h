#ifndef HF_POSTHF_CASSCF_GRADIENT_H
#define HF_POSTHF_CASSCF_GRADIENT_H

#include <expected>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "base/types.h"

namespace HartreeFock::Gradient
{
    // Analytic nuclear gradient of a state-specific CASSCF energy, natoms x 3
    // in Ha/Bohr (docs/CASSCF_GRADIENTS_SCOPE.md step 1). The energy is
    // stationary in the orbitals and the CI vector, so there is no response
    // term:
    //   dE/dR = sum D dh/dR - sum W dS/dR + 1/4 sum Gamma d(pq|rs)/dR + dVnn/dR.
    // Reads the densities run_casscf published for this geometry
    // (Results::mcscf) and refuses them when they are not stationary or are
    // state-averaged. Exact integrals only.
    std::expected<Eigen::MatrixXd, std::string> compute_casscf_gradient(
        const HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs);
} // namespace HartreeFock::Gradient

#endif // HF_POSTHF_CASSCF_GRADIENT_H
