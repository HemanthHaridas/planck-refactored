#ifndef DFT_RESPONSE_EIGENSOLVER_H
#define DFT_RESPONSE_EIGENSOLVER_H

#include <expected>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "base/types.h"

// Lowest roots of the TDA and Casida response problems
// (docs/TDDFT_MATRIX_FREE_SCOPE.md). Nothing here knows about DFT.
namespace DFT
{
    // X and Y with |X|^2 - |Y|^2 = 1; Y is zero in TDA.
    struct ResponseEigenpair
    {
        double omega = 0.0;
        Eigen::VectorXd x;
        Eigen::VectorXd y;
    };

    // Full diagonalization for given A and B. Casida drops roots with
    // omega^2 <= 0 and needs a positive definite A - B.
    std::expected<std::vector<ResponseEigenpair>, std::string> solve_response_problem(
        const Eigen::Ref<const Eigen::MatrixXd> &A,
        const Eigen::Ref<const Eigen::MatrixXd> &B,
        HartreeFock::LinearResponseMethod method,
        int nroots);

    // {(A + B) X, (A - B) Y}, column by column. NaN means the action failed.
    using ResponsePairAction = std::function<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>(
        const Eigen::MatrixXd &, const Eigen::MatrixXd &)>;

    struct ResponseSolverOptions
    {
        double tolerance = 1e-6; // residual norm of each requested root
        int max_iterations = 100;
        int max_subspace = 0;    // 0: 30 times the number of tracked roots
    };

    struct ResponseSolution
    {
        std::vector<ResponseEigenpair> roots; // ascending; fewer than asked if fewer exist
        std::vector<double> residuals;        // one per root
        int iterations = 0;
        int products = 0; // trial vectors the action was applied to
        // A + B has a negative eigenvalue: the reference is not a minimum, and
        // Casida roots with omega^2 < 0 were dropped.
        bool unstable_reference = false;
    };

    // The same roots from the action alone, by a block subspace iteration.
    // `gaps` are the orbital-energy differences, which pick the start vectors
    // and precondition the residuals. A root that does not converge is an error.
    std::expected<ResponseSolution, std::string> solve_response_iteratively(
        const ResponsePairAction &action,
        const Eigen::VectorXd &gaps,
        HartreeFock::LinearResponseMethod method,
        int nroots,
        const ResponseSolverOptions &options = {});
} // namespace DFT

#endif // DFT_RESPONSE_EIGENSOLVER_H
