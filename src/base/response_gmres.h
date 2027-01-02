#pragma once

// Checked restarted GMRES shared by production DH response and diagnostic oracles.
#include <Eigen/Dense>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <expected>
#include <exception>
#include <limits>
#include <functional>
#include <string>
#include <vector>

namespace DFT::Response
{
    using Action = std::function<std::expected<Eigen::VectorXd, std::string>(const Eigen::VectorXd &)>;
    struct Solve
    {
        Eigen::VectorXd x;
        std::vector<double> true_residuals;
        int iterations = 0;
        int action_count = 0;
        int restarts = 0;
        std::size_t krylov_matrix_bytes = 0; // peak basis/directions/H storage, not process RSS
        bool converged = false;
    };

    // Restarted, right-preconditioned GMRES with two-pass modified Gram-Schmidt.
    // No dense operator, dense solution, or SPD assumption enters this solve.
    // Every acceptance check uses a fresh action and the unpreconditioned residual.
    inline std::expected<Solve, std::string> gmres(
        const Action &action, const Eigen::VectorXd &b, const Eigen::VectorXd &diagonal,
        double tolerance = 1e-12, int restart = 24, int max_iterations = 256)
    {
        const Eigen::Index n = b.size();
        if (!action || n == 0 || n > std::numeric_limits<int>::max() || diagonal.size() != n || !b.allFinite() ||
            !diagonal.allFinite() || !std::isfinite(tolerance) || tolerance <= 0 ||
            restart <= 0 || max_iterations <= 0)
            return std::unexpected("GMRES: invalid inputs");
        Solve out;
        const auto apply = [&](const Eigen::VectorXd &x) -> std::expected<Eigen::VectorXd, std::string>
        {
            ++out.action_count;
            try
            {
                auto y = action(x);
                if (!y) return std::unexpected(y.error());
                if (y->size() != n || !y->allFinite())
                    return std::unexpected("GMRES: nonfinite or wrong-sized action");
                return y;
            }
            catch (const std::exception &e) { return std::unexpected(std::string("GMRES action: ")+e.what()); }
            catch (...) { return std::unexpected("GMRES action: unknown exception"); }
        };
        const Eigen::VectorXd inverse = diagonal.cwiseAbs().cwiseMax(1e-8).cwiseInverse();
        const double target = tolerance * std::max(1.0, b.cwiseAbs().maxCoeff());
        if (!std::isfinite(target)) return std::unexpected("GMRES: nonfinite residual target");
        out.x = Eigen::VectorXd::Zero(n);
        Eigen::VectorXd ax = Eigen::VectorXd::Zero(n);
        Eigen::VectorXd residual = b;
        out.true_residuals.push_back(residual.cwiseAbs().maxCoeff());
        if (out.true_residuals.back() <= target)
        {
            out.converged = true;
            return out;
        }
        while (out.iterations < max_iterations)
        {
            if (out.iterations) ++out.restarts;
            const int width = std::min({restart, static_cast<int>(n), max_iterations - out.iterations});
            Eigen::MatrixXd basis = Eigen::MatrixXd::Zero(n, width + 1);
            Eigen::MatrixXd directions = Eigen::MatrixXd::Zero(n, width);
            Eigen::MatrixXd az = Eigen::MatrixXd::Zero(n, width);
            Eigen::MatrixXd h = Eigen::MatrixXd::Zero(width + 1, width);
            out.krylov_matrix_bytes = std::max(out.krylov_matrix_bytes,
                sizeof(double)*static_cast<std::size_t>(basis.size()+directions.size()+az.size()+h.size()));
            const Eigen::VectorXd start = out.x;
            const Eigen::VectorXd ax0 = ax;
            const double beta = residual.norm();
            if (!std::isfinite(beta) || beta==0.0) return std::unexpected("GMRES: invalid residual norm");
            basis.col(0) = residual / beta;
            for (int j = 0; j < width; ++j)
            {
                directions.col(j) = inverse.cwiseProduct(basis.col(j));
                auto applied = apply(directions.col(j));
                if (!applied) return std::unexpected(applied.error());
                az.col(j) = *applied;
                Eigen::VectorXd w = *applied;
                const double initial_norm = w.norm();
                if (!std::isfinite(initial_norm)) return std::unexpected("GMRES: nonfinite action norm");
                for (int pass = 0; pass < 2; ++pass)
                    for (int i = 0; i <= j; ++i)
                    {
                        const double dot = basis.col(i).dot(w);
                        h(i, j) += dot;
                        w.noalias() -= dot * basis.col(i);
                    }
                h(j + 1, j) = w.norm();
                if (!std::isfinite(h(j+1,j))) return std::unexpected("GMRES: nonfinite Arnoldi norm");
                const bool breakdown = h(j + 1, j) <= 1e-14 * std::max(1.0, initial_norm);
                if (!breakdown) basis.col(j + 1) = w / h(j + 1, j);
                Eigen::VectorXd target_vector = Eigen::VectorXd::Zero(j + 2);
                target_vector(0) = beta;
                const Eigen::VectorXd y = h.topLeftCorner(j + 2, j + 1)
                    .colPivHouseholderQr().solve(target_vector);
                out.x = start + directions.leftCols(j + 1) * y;
                if (!out.x.allFinite()) return std::unexpected("GMRES: nonfinite iterate");
                // A is linear: A x = A x0 + (A Z) y uses the products already
                // held, avoiding a second operator action per iteration.
                ax = ax0 + az.leftCols(j + 1) * y;
                residual = b - ax;
                ++out.iterations;
                const double est_res = residual.cwiseAbs().maxCoeff();
                if (est_res <= target)
                {
                    auto fresh = apply(out.x);
                    if (!fresh) return std::unexpected(fresh.error());
                    ax = std::move(*fresh);
                    residual = b - ax;
                    const double true_res = residual.cwiseAbs().maxCoeff();
                    out.true_residuals.push_back(true_res);
                    if (true_res <= target)
                    {
                        out.converged = true;
                        return out;
                    }
                    // Drift on confirmation: restart Krylov subspace from fresh residual.
                    break;
                }
                out.true_residuals.push_back(est_res);
                if (breakdown) return out; // Report failure; never substitute dense Z.
            }
        }
        return out;
    }

    // ── Block form: k right-hand sides, one batched action per iteration ─────
    //
    // Column c of the action's input and output is one vector, so an operator
    // whose cost is one integral pass however many columns it gets (the
    // orbital Hessian on SCF::fock_batch) pays one pass per iteration for all
    // k systems instead of k.
    //
    // Each column runs its own restarted, right-preconditioned GMRES in
    // lockstep with the others. Unlike gmres() above, an iteration costs ONE
    // action, not two: A is linear, so A x = A x0 + (A Z) y from the products
    // of the Krylov directions it already holds, and the residual is computed
    // from those. A fresh action confirms a column only when its residual
    // passes; if the fresh residual fails (drift), the column restarts from
    // it. Same acceptance target as gmres(): max|b − A x| ≤ tol·max(1, max|b|).
    using BatchAction = std::function<std::expected<Eigen::MatrixXd, std::string>(const Eigen::MatrixXd &)>;
    struct BatchSolve
    {
        Eigen::MatrixXd x;
        std::vector<double> residuals; // per column, the last confirmed or computed
        std::vector<int> iterations;   // per column
        int batched_actions = 0;
        bool converged = false;        // every column
    };

    inline std::expected<BatchSolve, std::string> gmres_batch(
        const BatchAction &action, const Eigen::MatrixXd &B, const Eigen::VectorXd &diagonal,
        double tolerance = 1e-12, int restart = 24, int max_iterations = 256)
    {
        const Eigen::Index n = B.rows(), k = B.cols();
        if (!action || n == 0 || k == 0 || diagonal.size() != n || !B.allFinite() || !diagonal.allFinite() ||
            !std::isfinite(tolerance) || tolerance <= 0 || restart <= 0 || max_iterations <= 0)
            return std::unexpected("GMRES (block): invalid inputs");
        BatchSolve out;
        out.x = Eigen::MatrixXd::Zero(n, k);
        out.residuals.assign(static_cast<std::size_t>(k), 0.0);
        out.iterations.assign(static_cast<std::size_t>(k), 0);
        const auto apply = [&](const Eigen::MatrixXd &X) -> std::expected<Eigen::MatrixXd, std::string>
        {
            ++out.batched_actions;
            try
            {
                auto Y = action(X);
                if (!Y) return std::unexpected(Y.error());
                if (Y->rows() != n || Y->cols() != X.cols() || !Y->allFinite())
                    return std::unexpected("GMRES (block): nonfinite or wrong-sized action");
                return Y;
            }
            catch (const std::exception &e) { return std::unexpected(std::string("GMRES action: ") + e.what()); }
            catch (...) { return std::unexpected("GMRES action: unknown exception"); }
        };
        const Eigen::VectorXd inverse = diagonal.cwiseAbs().cwiseMax(1e-8).cwiseInverse();

        enum class State { Active, Confirm, Done, Stopped };
        struct Column
        {
            State state = State::Active;
            double target = 0.0;
            Eigen::VectorXd r, x0, ax0;
            Eigen::MatrixXd V, Z, AZ, H;
            double beta = 0.0;
            int j = 0, width = 0;
        };
        std::vector<Column> col(static_cast<std::size_t>(k));
        // A new restart cycle from out.x.col(c) with residual r.
        const auto start_cycle = [&](Eigen::Index c)
        {
            Column &s = col[static_cast<std::size_t>(c)];
            const int used = out.iterations[static_cast<std::size_t>(c)];
            s.width = std::min({restart, static_cast<int>(n), max_iterations - used});
            s.beta = s.r.norm();
            if (s.width <= 0 || !std::isfinite(s.beta) || s.beta == 0.0)
            {
                s.state = State::Stopped;
                return;
            }
            s.state = State::Active;
            s.x0 = out.x.col(c);
            s.ax0 = B.col(c) - s.r;
            s.V = Eigen::MatrixXd::Zero(n, s.width + 1);
            s.Z = Eigen::MatrixXd::Zero(n, s.width);
            s.AZ = Eigen::MatrixXd::Zero(n, s.width);
            s.H = Eigen::MatrixXd::Zero(s.width + 1, s.width);
            s.V.col(0) = s.r / s.beta;
            s.j = 0;
        };
        for (Eigen::Index c = 0; c < k; ++c)
        {
            Column &s = col[static_cast<std::size_t>(c)];
            s.target = tolerance * std::max(1.0, B.col(c).cwiseAbs().maxCoeff());
            s.r = B.col(c); // x = 0, so A x = 0 without an action
            out.residuals[static_cast<std::size_t>(c)] = s.r.cwiseAbs().maxCoeff();
            if (out.residuals[static_cast<std::size_t>(c)] <= s.target)
                s.state = State::Done;
            else
                start_cycle(c);
        }

        while (true)
        {
            std::vector<Eigen::Index> active;
            for (Eigen::Index c = 0; c < k; ++c)
                if (col[static_cast<std::size_t>(c)].state == State::Active)
                    active.push_back(c);
            if (!active.empty())
            {
                Eigen::MatrixXd Zb(n, static_cast<Eigen::Index>(active.size()));
                for (std::size_t a = 0; a < active.size(); ++a)
                {
                    Column &s = col[static_cast<std::size_t>(active[a])];
                    s.Z.col(s.j) = inverse.cwiseProduct(s.V.col(s.j));
                    Zb.col(static_cast<Eigen::Index>(a)) = s.Z.col(s.j);
                }
                auto W = apply(Zb);
                if (!W) return std::unexpected(W.error());
                for (std::size_t a = 0; a < active.size(); ++a)
                {
                    const Eigen::Index c = active[a];
                    Column &s = col[static_cast<std::size_t>(c)];
                    const int j = s.j;
                    s.AZ.col(j) = W->col(static_cast<Eigen::Index>(a));
                    Eigen::VectorXd w = s.AZ.col(j);
                    const double initial_norm = w.norm();
                    for (int pass = 0; pass < 2; ++pass)
                        for (int i = 0; i <= j; ++i)
                        {
                            const double dot = s.V.col(i).dot(w);
                            s.H(i, j) += dot;
                            w.noalias() -= dot * s.V.col(i);
                        }
                    s.H(j + 1, j) = w.norm();
                    if (!std::isfinite(s.H(j + 1, j)))
                        return std::unexpected("GMRES (block): nonfinite Arnoldi norm");
                    const bool breakdown = s.H(j + 1, j) <= 1e-14 * std::max(1.0, initial_norm);
                    if (!breakdown)
                        s.V.col(j + 1) = w / s.H(j + 1, j);
                    Eigen::VectorXd e1 = Eigen::VectorXd::Zero(j + 2);
                    e1(0) = s.beta;
                    const Eigen::VectorXd y = s.H.topLeftCorner(j + 2, j + 1).colPivHouseholderQr().solve(e1);
                    out.x.col(c) = s.x0 + s.Z.leftCols(j + 1) * y;
                    s.r = B.col(c) - (s.ax0 + s.AZ.leftCols(j + 1) * y);
                    if (!out.x.col(c).allFinite() || !s.r.allFinite())
                        return std::unexpected("GMRES (block): nonfinite iterate");
                    ++out.iterations[static_cast<std::size_t>(c)];
                    ++s.j;
                    out.residuals[static_cast<std::size_t>(c)] = s.r.cwiseAbs().maxCoeff();
                    if (out.residuals[static_cast<std::size_t>(c)] <= s.target)
                        s.state = State::Confirm;
                    else if (breakdown)
                        s.state = State::Stopped; // invariant subspace, no progress left
                    else if (s.j == s.width)
                        start_cycle(c);
                }
            }

            // Confirm candidates with one fresh action for all of them.
            std::vector<Eigen::Index> confirm;
            for (Eigen::Index c = 0; c < k; ++c)
                if (col[static_cast<std::size_t>(c)].state == State::Confirm)
                    confirm.push_back(c);
            if (!confirm.empty())
            {
                Eigen::MatrixXd Xc(n, static_cast<Eigen::Index>(confirm.size()));
                for (std::size_t a = 0; a < confirm.size(); ++a)
                    Xc.col(static_cast<Eigen::Index>(a)) = out.x.col(confirm[a]);
                auto R = apply(Xc);
                if (!R) return std::unexpected(R.error());
                for (std::size_t a = 0; a < confirm.size(); ++a)
                {
                    const Eigen::Index c = confirm[a];
                    Column &s = col[static_cast<std::size_t>(c)];
                    s.r = B.col(c) - R->col(static_cast<Eigen::Index>(a));
                    out.residuals[static_cast<std::size_t>(c)] = s.r.cwiseAbs().maxCoeff();
                    if (out.residuals[static_cast<std::size_t>(c)] <= s.target)
                        s.state = State::Done;
                    else
                        start_cycle(c);
                }
            }
            if (active.empty() && confirm.empty())
                break;
        }
        out.converged = std::all_of(col.begin(), col.end(), [](const Column &s) { return s.state == State::Done; });
        return out;
    }
}
