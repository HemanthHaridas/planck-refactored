// Block TDA/Casida eigensolver (src/dft/response_eigensolver.cpp) against the
// full diagonalization of the same A and B (docs/TDDFT_MATRIX_FREE_SCOPE.md).
#include "dft/response_eigensolver.h"

#include <Eigen/Dense>

#include <cmath>
#include <format>
#include <iostream>
#include <limits>
#include <random>
#include <string>

namespace
{
    using Method = HartreeFock::LinearResponseMethod;
    using Eigen::MatrixXd;
    using Eigen::VectorXd;
    bool ok = true;

    void check(bool passed, const std::string &what)
    {
        if (!passed)
        {
            std::cerr << "FAIL: " << what << '\n';
            ok = false;
        }
    }

    struct Problem
    {
        MatrixXd A, B;
        VectorXd gaps;
        DFT::ResponsePairAction action() const
        {
            return [plus = MatrixXd(A + B), minus = MatrixXd(A - B)](const MatrixXd &X, const MatrixXd &Y)
            { return std::pair<MatrixXd, MatrixXd>(plus * X, minus * Y); };
        }
    };

    MatrixXd random_symmetric(int n, double scale, std::mt19937 &rng)
    {
        std::uniform_real_distribution<double> u(-scale, scale);
        const MatrixXd R = MatrixXd::NullaryExpr(n, n, [&] { return u(rng); });
        return 0.5 * (R + R.transpose());
    }

    // Gaps from 0.3 to 3 Ha with couplings that reorder the lowest roots.
    Problem random_problem(int n)
    {
        std::mt19937 rng(20270101);
        Problem p;
        p.gaps = VectorXd::LinSpaced(n, 0.3, 3.0);
        p.A = random_symmetric(n, 0.03, rng);
        p.A.diagonal() += p.gaps;
        p.B = random_symmetric(n, 0.03, rng);
        return p;
    }

    DFT::ResponseSolution compare(const std::string &name, const Problem &p, Method method, int nroots,
                                  const DFT::ResponseSolverOptions &options = {}, bool vectors = true)
    {
        const auto full = DFT::solve_response_problem(p.A, p.B, method, nroots);
        const auto got = DFT::solve_response_iteratively(p.action(), p.gaps, method, nroots, options);
        check(full.has_value(), name + ": full solve");
        check(got.has_value(), name + ": " + (got ? "" : got.error()));
        if (!full || !got)
            return {};
        check(got->roots.size() == full->size(), name + ": root count");
        for (std::size_t r = 0; r < std::min(full->size(), got->roots.size()); ++r)
        {
            const auto &f = (*full)[r], &g = got->roots[r];
            check(std::abs(f.omega - g.omega) < 1e-10,
                  std::format("{}: root {} is {:.12f}, full {:.12f}", name, r + 1, g.omega, f.omega));
            check(std::abs(g.x.squaredNorm() - g.y.squaredNorm() - 1.0) < 1e-10, name + ": normalization");
            // |X_f.X_g - Y_f.Y_g| = 1 for the same nondegenerate root.
            if (vectors)
                check(std::abs(std::abs(f.x.dot(g.x) - f.y.dot(g.y)) - 1.0) < 1e-9, name + ": vector");
            check(got->residuals[r] < 1e-6, name + ": residual");
        }
        return *got;
    }
} // namespace

int main()
{
    const Problem p = random_problem(400);
    for (const Method method : {Method::TDA, Method::Casida})
    {
        const std::string tag = method == Method::TDA ? "TDA" : "Casida";
        for (int nroots = 1; nroots <= 10; ++nroots)
        {
            const auto s = compare(std::format("{} {} roots", tag, nroots), p, method, nroots);
            check(s.products > 0 && s.products < 400 && !s.unstable_reference, tag + ": iterative, stable");
            if (nroots == 4 || nroots == 10)
                std::cout << std::format("{} {} roots: {} iterations, {} products\n", tag, nroots,
                                         s.iterations, s.products);
        }

        // The smallest subspace: 6 vectors per tracked root, so it restarts.
        const auto restarted = compare(tag + " restarted", p, method, 4, {.max_subspace = 1});
        check(restarted.products > 6 * 8, tag + ": the restart case must exceed its subspace");

        // Small enough to be solved whole, in one pass.
        const auto whole = compare(tag + " whole space", random_problem(12), method, 4);
        check(whole.iterations == 1 && whole.products == 12, tag + ": whole space in one pass");
        compare(tag + " all roots", random_problem(5), method, 9);
        compare(tag + " one excitation", random_problem(1), method, 3);

        // Two irreps. The second has the larger gaps, but a uniform attraction
        // pulls its lowest root below everything in the first.
        Problem blocks = random_problem(200);
        for (MatrixXd *X : {&blocks.A, &blocks.B})
            for (int i = 0; i < 200; ++i)
                for (int j = 0; j < 200; ++j)
                    if (i % 2 != j % 2)
                        (*X)(i, j) = 0.0;
        for (int i = 1; i < 200; i += 2)
        {
            blocks.gaps(i) += 0.01;
            for (int j = 1; j < 200; j += 2)
                blocks.A(i, j) -= 0.008;
            blocks.A(i, i) += 0.01;
        }
        for (const int nroots : {1, 2, 5})
            compare(std::format("{} two irreps, {} roots", tag, nroots), blocks, method, nroots);
        const auto lowest = DFT::solve_response_iteratively(blocks.action(), blocks.gaps, method, 1);
        check(lowest && lowest->roots[0].x(1) != 0.0 && std::abs(lowest->roots[0].x(0)) < 1e-12,
              tag + ": the lowest root belongs to the second irrep");

        // Every root doubly degenerate; asking for three cuts a pair.
        const Problem half = random_problem(100);
        Problem twice;
        twice.A = MatrixXd::Zero(200, 200);
        twice.B = twice.A;
        twice.gaps.resize(200);
        twice.gaps << half.gaps, half.gaps;
        twice.A.topLeftCorner(100, 100) = twice.A.bottomRightCorner(100, 100) = half.A;
        twice.B.topLeftCorner(100, 100) = twice.B.bottomRightCorner(100, 100) = half.B;
        for (const int nroots : {2, 3, 4})
            compare(std::format("{} degenerate, {} roots", tag, nroots), twice, method, nroots, {}, false);

        // Twenty equal gaps that do not couple, and the lowest root on one of
        // the last: taking only the first few start vectors would miss it.
        Problem equal = random_problem(200);
        equal.gaps.head(20).setConstant(0.25);
        for (MatrixXd *X : {&equal.A, &equal.B})
        {
            X->topRows(20).setZero();
            X->leftCols(20).setZero();
        }
        equal.A.diagonal().head(20) = equal.gaps.head(20);
        equal.A(17, 17) -= 0.05;
        compare(tag + " equal gaps", equal, method, 1);

        // Failures are errors, never roots.
        const auto stopped = DFT::solve_response_iteratively(p.action(), p.gaps, method, 4, {.max_iterations = 2});
        check(!stopped && stopped.error().contains("not converged"), tag + ": unconverged roots are refused");
        const auto broken = DFT::solve_response_iteratively(
            [](const MatrixXd &X, const MatrixXd &Y)
            {
                return std::pair<MatrixXd, MatrixXd>(
                    MatrixXd::Constant(X.rows(), X.cols(), std::numeric_limits<double>::quiet_NaN()), Y);
            },
            p.gaps, method, 4);
        check(!broken && broken.error().contains("non-finite"), tag + ": a failed action is refused");
    }

    // A + B with one negative eigenvalue: Casida drops that root and says so.
    Problem unstable = random_problem(300);
    unstable.A(0, 0) -= 0.2;
    unstable.B(0, 0) -= 0.3;
    const auto flagged = compare("Casida unstable", unstable, Method::Casida, 4);
    check(flagged.unstable_reference, "an unstable reference is flagged");

    // A - B not positive definite has no Casida solution.
    Problem indefinite = random_problem(300);
    indefinite.A(0, 0) -= 0.2;
    indefinite.B(0, 0) += 0.3;
    const auto refused =
        DFT::solve_response_iteratively(indefinite.action(), indefinite.gaps, Method::Casida, 4);
    check(!refused && refused.error().contains("positive definite"), "an indefinite A - B is refused");

    if (ok)
        std::cout << "response eigensolver PASS\n";
    return ok ? 0 : 1;
}
