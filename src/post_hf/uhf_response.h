#ifndef HF_POSTHF_UHF_RESPONSE_H
#define HF_POSTHF_UHF_RESPONSE_H

#include <Eigen/Core>
#include <expected>
#include <string>
#include <vector>

#include "base/types.h"
#include "integrals/shellpair.h"

namespace HartreeFock::Correlation
{
    struct UHFCphfSolution
    {
        Eigen::MatrixXd alpha;
        Eigen::MatrixXd beta;
    };

    // UHF Z-vector with the matrix-free OrbitalHessian
    // (post_hf/orbital_hessian.h), by preconditioned GMRES.
    std::expected<UHFCphfSolution, std::string> solve_uhf_cphf(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const Eigen::MatrixXd &coeff_alpha,
        const Eigen::MatrixXd &coeff_beta,
        const Eigen::VectorXd &energy_alpha,
        const Eigen::VectorXd &energy_beta,
        int nocc_alpha,
        int nocc_beta,
        const Eigen::MatrixXd &rhs_alpha,
        const Eigen::MatrixXd &rhs_beta);

    // ROHF Z-vector: A z = −rhs on OrbitalHessian::rohf (its packing, its
    // ½ ∂²E convention), by the same preconditioned GMRES. C: the common
    // ROHF orbitals (closed | open | virtual); F_alpha, F_beta: the converged
    // AO spin Focks.
    std::expected<Eigen::VectorXd, std::string> solve_rohf_cphf(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const Eigen::MatrixXd &C,
        const Eigen::MatrixXd &F_alpha,
        const Eigen::MatrixXd &F_beta,
        int n_closed,
        int n_open,
        const Eigen::VectorXd &rhs);
} // namespace HartreeFock::Correlation

#endif
