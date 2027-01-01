#include "response_eigensolver.h"

#include <Eigen/Eigenvalues>
#include <Eigen/QR>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>

namespace DFT
{
    std::expected<std::vector<ResponseEigenpair>, std::string> solve_response_problem(
        const Eigen::Ref<const Eigen::MatrixXd> &A,
        const Eigen::Ref<const Eigen::MatrixXd> &B,
        HartreeFock::LinearResponseMethod method,
        int nroots)
    {
        if (A.rows() != A.cols() || B.rows() != B.cols() || A.rows() != B.rows())
            return std::unexpected("TDDFT response matrices must be square and dimension-matched");

        const int dimension = static_cast<int>(A.rows());
        const int roots_to_keep = std::min(std::max(nroots, 1), dimension);
        std::vector<ResponseEigenpair> roots;
        roots.reserve(static_cast<std::size_t>(roots_to_keep));

        if (method == HartreeFock::LinearResponseMethod::TDA)
        {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(0.5 * (A + A.transpose()));
            if (solver.info() != Eigen::Success)
                return std::unexpected("TDA diagonalization failed");

            for (int root = 0; root < roots_to_keep; ++root)
            {
                roots.push_back(
                    ResponseEigenpair{
                        .omega = solver.eigenvalues()(root),
                        .x = solver.eigenvectors().col(root),
                        .y = Eigen::VectorXd::Zero(dimension)});
            }
            return roots;
        }

        const Eigen::MatrixXd S = 0.5 * ((A - B) + (A - B).transpose());
        const Eigen::MatrixXd T = 0.5 * ((A + B) + (A + B).transpose());

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> s_solver(S);
        if (s_solver.info() != Eigen::Success)
            return std::unexpected("Casida metric diagonalization failed");

        const Eigen::VectorXd s_evals = s_solver.eigenvalues();
        if (s_evals.minCoeff() <= 1.0e-10)
        {
            return std::unexpected(std::format(
                "Casida metric A-B is not positive definite (min eigenvalue = {:.3e})",
                s_evals.minCoeff()));
        }

        const Eigen::MatrixXd s_vectors = s_solver.eigenvectors();
        const Eigen::VectorXd s_sqrt_diag = s_evals.array().sqrt();
        const Eigen::VectorXd s_inv_sqrt_diag = s_sqrt_diag.array().inverse();
        const Eigen::MatrixXd s_sqrt =
            s_vectors * s_sqrt_diag.asDiagonal() * s_vectors.transpose();
        const Eigen::MatrixXd s_inv_sqrt =
            s_vectors * s_inv_sqrt_diag.asDiagonal() * s_vectors.transpose();

        Eigen::MatrixXd casida = s_sqrt * T * s_sqrt;
        casida = 0.5 * (casida + casida.transpose());

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(casida);
        if (solver.info() != Eigen::Success)
            return std::unexpected("Full Casida diagonalization failed");

        int accepted = 0;
        for (int root = 0; root < dimension && accepted < roots_to_keep; ++root)
        {
            const double omega_sq = solver.eigenvalues()(root);
            if (omega_sq <= 1.0e-12)
                continue;

            const double omega = std::sqrt(omega_sq);
            const Eigen::VectorXd f = solver.eigenvectors().col(root);
            Eigen::VectorXd x_plus_y = (s_sqrt * f) / std::sqrt(omega);
            Eigen::VectorXd x_minus_y = (s_inv_sqrt * f) * std::sqrt(omega);
            Eigen::VectorXd x = 0.5 * (x_plus_y + x_minus_y);
            Eigen::VectorXd y = 0.5 * (x_plus_y - x_minus_y);

            const double norm = x.squaredNorm() - y.squaredNorm();
            if (std::abs(norm) > 1.0e-12)
            {
                const double scale = 1.0 / std::sqrt(std::abs(norm));
                x *= scale;
                y *= scale;
            }

            roots.push_back(ResponseEigenpair{.omega = omega, .x = std::move(x), .y = std::move(y)});
            ++accepted;
        }

        if (roots.empty())
            return std::unexpected("Full Casida solve did not yield any positive excitation energies");

        return roots;
    }

    namespace
    {
        // Appends the columns of `candidates` to the orthonormal V, orthogonalized
        // twice. A column that is dependent to 1e-8 of its own length is dropped.
        void extend_basis(Eigen::MatrixXd &V, const Eigen::MatrixXd &candidates)
        {
            for (Eigen::Index c = 0; c < candidates.cols() && V.cols() < V.rows(); ++c)
            {
                Eigen::VectorXd v = candidates.col(c);
                const double length = v.norm();
                if (length == 0.0)
                    continue;
                v /= length;
                for (int pass = 0; pass < 2; ++pass)
                    v -= V * (V.transpose() * v).eval();
                const double remaining = v.norm();
                if (remaining < 1e-8)
                    continue;
                V.conservativeResize(Eigen::NoChange, V.cols() + 1);
                V.col(V.cols() - 1) = v / remaining;
            }
        }

        // Unit vectors on the lowest `wanted` gaps and on every gap within
        // 1e-3 Ha of the last: a subspace cannot leave the irreps it starts in,
        // so a degenerate set is taken whole.
        Eigen::MatrixXd start_vectors(const Eigen::VectorXd &gaps, int wanted)
        {
            const int n = static_cast<int>(gaps.size());
            std::vector<int> order(static_cast<std::size_t>(n));
            std::iota(order.begin(), order.end(), 0);
            std::ranges::stable_sort(order, {}, [&](int i) { return gaps(i); });
            const double last = gaps(order[static_cast<std::size_t>(wanted - 1)]) + 1e-3;
            int count = wanted;
            while (count < n && gaps(order[static_cast<std::size_t>(count)]) <= last)
                ++count;
            Eigen::MatrixXd V = Eigen::MatrixXd::Zero(n, count);
            for (int c = 0; c < count; ++c)
                V(order[static_cast<std::size_t>(c)], c) = 1.0;
            return V;
        }

        Eigen::VectorXd precondition(const Eigen::VectorXd &residual, const Eigen::VectorXd &gaps, double shift)
        {
            return residual.binaryExpr(gaps, [shift](double r, double gap)
            {
                const double d = gap - shift;
                return r / (std::abs(d) < 1e-3 ? std::copysign(1e-3, d) : d);
            });
        }
    } // namespace

    std::expected<ResponseSolution, std::string> solve_response_iteratively(
        const ResponsePairAction &action,
        const Eigen::VectorXd &gaps,
        HartreeFock::LinearResponseMethod method,
        int nroots,
        const ResponseSolverOptions &options)
    {
        const int n = static_cast<int>(gaps.size());
        if (n == 0 || nroots < 1)
            return std::unexpected("response eigensolver: no excitations or no roots requested");
        const bool casida = method == HartreeFock::LinearResponseMethod::Casida;
        const int wanted = std::min(nroots, n);
        // Guard roots: one of them may fall below a requested root once both
        // have relaxed. They are followed to a looser residual.
        const int tracked = std::min(n, wanted + std::clamp(wanted, 4, 8));
        const double guard_tolerance = std::max(1e-3, options.tolerance);
        // A restart keeps up to 2 vectors per tracked root and the next
        // correction adds up to 2 more.
        const int limit = std::max(options.max_subspace > 0 ? options.max_subspace : 30 * tracked, 6 * tracked);

        // A space this small is solved whole: one pass, exact.
        Eigen::MatrixXd V = n <= 8 * tracked ? Eigen::MatrixXd::Identity(n, n) : start_vectors(gaps, tracked);
        Eigen::MatrixXd P(n, 0), M(n, 0); // (A + B) V and (A - B) V

        ResponseSolution result;
        double worst = 0.0;
        while (result.iterations < options.max_iterations)
        {
            ++result.iterations;
            const Eigen::Index have = P.cols(), added = V.cols() - have;
            const Eigen::MatrixXd trial = V.rightCols(added);
            const auto [plus, minus] = action(trial, trial);
            result.products += static_cast<int>(added);
            if (plus.rows() != n || minus.rows() != n || plus.cols() != added || minus.cols() != added)
                return std::unexpected("response eigensolver: the response action returned the wrong shape");
            if (!plus.allFinite() || !minus.allFinite())
                return std::unexpected("response eigensolver: the response action failed (non-finite values)");
            P.conservativeResize(Eigen::NoChange, V.cols());
            M.conservativeResize(Eigen::NoChange, V.cols());
            P.rightCols(added) = plus;
            M.rightCols(added) = minus;

            Eigen::MatrixXd Mp = V.transpose() * P, Mm = V.transpose() * M;
            Mp = (0.5 * (Mp + Mp.transpose())).eval();
            Mm = (0.5 * (Mm + Mm.transpose())).eval();
            auto reduced = solve_response_problem(0.5 * (Mp + Mm), 0.5 * (Mp - Mm), method, tracked);
            if (!reduced)
                return std::unexpected("response eigensolver: " + reduced.error());

            const int found = static_cast<int>(reduced->size());
            const int keep = std::min(wanted, found);
            result.roots.clear();
            result.residuals.clear();
            Eigen::MatrixXd corrections(n, 2 * found);
            Eigen::MatrixXd restart(V.cols(), 2 * found); // in the basis V
            int n_corrections = 0;
            worst = 0.0;
            for (int r = 0; r < found; ++r)
            {
                const ResponseEigenpair &root = (*reduced)[static_cast<std::size_t>(r)];
                const Eigen::VectorXd sum = root.x + root.y, difference = root.x - root.y;
                const Eigen::VectorXd r_plus = P * sum - root.omega * (V * difference);
                const Eigen::VectorXd r_minus = M * difference - root.omega * (V * sum);
                const Eigen::VectorXd r_x = 0.5 * (r_plus + r_minus), r_y = 0.5 * (r_plus - r_minus);
                const double norm = casida ? std::hypot(r_x.norm(), r_y.norm()) : r_x.norm();
                restart.col(r) = root.x;
                restart.col(found + r) = root.y;
                if (r < keep)
                {
                    result.roots.push_back({root.omega, V * root.x, V * root.y});
                    result.residuals.push_back(norm);
                }
                const double tolerance = r < keep ? options.tolerance : guard_tolerance;
                worst = std::max(worst, norm / tolerance);
                if (norm <= tolerance)
                    continue;
                corrections.col(n_corrections++) = precondition(r_x, gaps, root.omega);
                if (casida)
                    corrections.col(n_corrections++) = precondition(r_y, gaps, -root.omega);
            }

            const bool complete = V.cols() == n; // the whole space: nothing to add
            if (worst <= 1.0 || complete)
            {
                const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(Mp, Eigen::EigenvaluesOnly);
                // The stability analysis's threshold: a zero mode is not unstable.
                result.unstable_reference = spectrum.eigenvalues()(0) < -1e-5;
                return result;
            }

            if (V.cols() + n_corrections > limit)
            {
                // Collapse onto the current roots. The products are rotated with
                // the basis, so a restart applies the action to nothing.
                Eigen::MatrixXd C(V.cols(), 0);
                extend_basis(C, restart);
                V = (V * C).eval();
                P = (P * C).eval();
                M = (M * C).eval();
            }
            const Eigen::Index before = V.cols();
            extend_basis(V, corrections.leftCols(n_corrections));
            if (V.cols() == before)
                break; // the corrections add no new direction
        }
        return std::unexpected(std::format(
            "response eigensolver: not converged after {} iterations; the largest residual is {:.1e} times its tolerance",
            result.iterations, worst));
    }

} // namespace DFT
