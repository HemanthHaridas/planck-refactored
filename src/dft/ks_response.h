#ifndef DFT_KS_RESPONSE_H
#define DFT_KS_RESPONSE_H

#include <expected>
#include <string>

#include <Eigen/Dense>

#include "base/types.h"
#include "functionals.h"
#include "prepared_system.h"
#include "scf/stability.h"

namespace DFT::Driver
{

    // Static or dynamic KS polarizability by CPKS.
    std::expected<Eigen::Matrix3d, std::string> compute_ks_polarizability(
        HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const InitializedFunctionals &functionals);

    // KS wavefunction stability on the spin-conserving KS (A + B): UKS
    // internal, and RKS -> RKS / RKS -> UKS from the closed-shell point.
    std::expected<HartreeFock::SCF::StabilityReport, std::string> analyze_uks_stability(
        HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const InitializedFunctionals &functionals,
        double tol = 1e-5);

    std::expected<HartreeFock::SCF::StabilityReport, std::string> analyze_rks_stability(
        HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const InitializedFunctionals &functionals,
        double tol = 1e-5);

} // namespace DFT::Driver

#endif // DFT_KS_RESPONSE_H
