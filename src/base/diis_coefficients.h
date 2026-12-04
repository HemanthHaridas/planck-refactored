#ifndef HF_BASE_DIIS_COEFFICIENTS_H
#define HF_BASE_DIIS_COEFFICIENTS_H

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace HartreeFock
{
    // ── Shared DIIS coefficient solve with conditioning guard ─────────────────
    //
    // Pulay's DIIS solves the bordered linear system
    //   [ G  -1 ] [ c   ]   [ 0 ]
    //   [-1   0 ] [ lam ] = [-1 ]
    // where G_{ij} = <e_i, e_j> is the m×m error-overlap (Gram) block.
    //
    // A common rescaling of all errors cannot change the minimizer. Normalize
    // the errors before forming G (avoiding under/overflow), then normalize the
    // active Gram block before bordering it with unit constraints. Otherwise
    // rank-revealing QR sees G ~ 1e-20 next to the unit border and discards the
    // objective near convergence, returning finite but non-minimizing weights.
    // This scaling is NOT regularization or a convergence-tolerance change.
    // Relative linear dependence may still require dropping old vectors. The
    // guard intervenes on genuine numerical breakdown:
    //   - the active Gram block is indefinite (a real negative eigenvalue, beyond
    //     a relative noise floor), or
    //   - the solved coefficients are non-finite or explosively large.
    // In either case it drops the OLDEST vector (least representative of the
    // current point) and retries, always keeping at least the two newest
    // vectors, falling back to the newest Fock if even the final solve fails.
    //
    // The returned coefficient vector has one entry per input error matrix;
    // entries for dropped (oldest) vectors are exactly zero, so callers keep
    // combining over their full history unchanged.
    //
    // Error is any Eigen dense type: SCF error matrices, CC amplitude
    // residual vectors.
    template <class Error = Eigen::MatrixXd> // default: braced-list callers
    Eigen::VectorXd solve_diis_coefficients(
        const std::vector<const Error *> &errors,
        double max_coeff_magnitude = 1e8)
    {
        const std::size_t m = errors.size();
        Eigen::VectorXd coeffs = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(m));
        if (m == 0)
            return coeffs;

        double error_scale = 0.0;
        for (const auto *error : errors)
        {
            if (!error || error->size() == 0 || !error->allFinite())
                throw std::invalid_argument("DIIS requires finite, nonempty error matrices");
            error_scale = std::max(error_scale, error->cwiseAbs().maxCoeff());
        }
        if (error_scale == 0.0)
        {
            coeffs(static_cast<Eigen::Index>(m - 1)) = 1.0;
            return coeffs;
        }

        // Full m×m Gram block; sub-blocks are taken as trailing (newest) corners.
        Eigen::MatrixXd G_full(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(m));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = i; j < m; ++j)
            {
                const double gij = ((errors[i]->array() / error_scale) *
                                    (errors[j]->array() / error_scale)).sum();
                G_full(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = gij;
                G_full(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(i)) = gij;
            }

        // `offset` is how many of the oldest vectors we have dropped. The active
        // block is the trailing (m-offset)×(m-offset) corner, i.e. the newest
        // vectors. Keep at least 2.
        std::size_t offset = 0;
        while (true)
        {
            const std::size_t k = m - offset; // active subspace size
            const Eigen::Index ki = static_cast<Eigen::Index>(k);
            Eigen::MatrixXd G = G_full.bottomRightCorner(ki, ki);
            const double gram_scale = G.cwiseAbs().maxCoeff();
            if (gram_scale == 0.0)
            {
                coeffs(static_cast<Eigen::Index>(m - 1)) = 1.0;
                return coeffs;
            }
            G /= gram_scale;

            bool acceptable = true;
            if (k > 2)
            {
                // Reject only a genuinely indefinite Gram block: a negative
                // eigenvalue below -noise·λ_max signals numerical corruption,
                // not the benign smallness of a converging subspace.
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
                if (es.info() != Eigen::Success)
                    acceptable = false;
                else
                {
                    const double lo = es.eigenvalues()(0);
                    const double hi = es.eigenvalues()(ki - 1);
                    if (lo < -1e-12 * std::max(hi, 1.0))
                        acceptable = false;
                }
            }

            if (acceptable || k <= 2)
            {
                // Solve the bordered system on the active block.
                Eigen::MatrixXd B = Eigen::MatrixXd::Zero(ki + 1, ki + 1);
                B.topLeftCorner(ki, ki) = G;
                for (Eigen::Index i = 0; i < ki; ++i)
                {
                    B(i, ki) = -1.0;
                    B(ki, i) = -1.0;
                }
                Eigen::VectorXd rhs = Eigen::VectorXd::Zero(ki + 1);
                rhs(ki) = -1.0;
                const Eigen::VectorXd sol = B.colPivHouseholderQr().solve(rhs);

                // Accept unless the solve itself produced something unusable.
                const bool usable =
                    sol.allFinite() &&
                    sol.head(ki).cwiseAbs().maxCoeff() <= max_coeff_magnitude &&
                    std::abs(sol.head(ki).sum() - 1.0) < 1e-8;
                if (usable)
                {
                    for (Eigen::Index i = 0; i < ki; ++i)
                        coeffs(static_cast<Eigen::Index>(offset) + i) = sol(i);
                    return coeffs;
                }
            }

            if (k <= 2)
            {
                coeffs(static_cast<Eigen::Index>(m - 1)) = 1.0;
                return coeffs;
            }
            ++offset; // drop one more of the oldest vectors and retry
        }
    }
} // namespace HartreeFock

#endif // HF_BASE_DIIS_COEFFICIENTS_H
