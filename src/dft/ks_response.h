#ifndef DFT_KS_RESPONSE_H
#define DFT_KS_RESPONSE_H

#include <expected>
#include <functional>
#include <memory>
#include <string>

#include <Eigen/Dense>

#include "base/types.h"
#include "functionals.h"
#include "ks_orbital_hessian.h"
#include "prepared_system.h"
#include "scf/stability.h"

namespace DFT
{

    // The spin-conserving KS orbital Hessian (A + B), and (A - B) beside it, at
    // the converged reference, on packed rotations [alpha (a*n_alpha + i) |
    // beta]. A UKS reference uses its own spins; an RKS one is the same operator
    // at the closed-shell point (C_a = C_b, P_a = P_b = P/2) with polarized
    // libxc handles, which this object owns behind stable pointers. The one
    // construction behind TDDFT, KS stability (both references) and the KS
    // polarizability (CPKS). `op` is empty when there are no rotations.
    struct SpinConservingKsHessian
    {
        std::unique_ptr<XC::Functional> x_pol, c_pol; // RKS only
        std::function<Eigen::VectorXd(const Eigen::VectorXd &)> op;
        UksBatchOp op_batch;      // the same (A + B) on every column at once
        UksPairOp pair;           // ((A + B) X, (A - B) Y) in one pass
        UksSpinPairOp spin_pair;  // the same with the spins tied, for RKS
        int n_alpha = 0, n_beta = 0, nva = 0, nvb = 0;
        Eigen::VectorXd diagonal; // orbital-energy differences, the preconditioner
    };

    std::expected<SpinConservingKsHessian, std::string> build_spin_conserving_ks_hessian(
        const HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional);

    // One spin channel of a closed-shell reference, on packed (a*n_occ + i)
    // rotations: +1 is the singlet, -1 the triplet.
    UksPairOp closed_shell_pair(UksSpinPairOp spin_pair, double beta_sign);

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

} // namespace DFT

#endif // DFT_KS_RESPONSE_H
