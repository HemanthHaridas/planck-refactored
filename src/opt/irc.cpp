#include "opt/irc.h"

#include <cmath>
#include <format>

#include "base/tables.h"
#include "io/logging.h"

namespace HartreeFock::Opt
{
    std::expected<Eigen::VectorXd, std::string> saddle_mode(const HartreeFock::Freq::HessianResult &h)
    {
        if (h.n_imaginary != 1)
            return std::unexpected(std::format("has {} imaginary frequencies, not 1: it is not a first-order "
                                               "saddle point.",
                                               h.n_imaginary));
        Eigen::Index k = 0;
        h.frequencies.minCoeff(&k);
        Eigen::VectorXd v = h.mass_weighted_modes.col(k).normalized();
        Eigen::Index big = 0;
        v.cwiseAbs().maxCoeff(&big); // Eigen returns the first of equal maxima
        if (v(big) < 0.0)
            v = -v;
        return v;
    }

    namespace
    {
        using Point = HartreeFock::Calculator::Results::IrcPoint;

        void log_geometry(const HartreeFock::Calculator &calc)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "IRC Geometry :", "Angstrom");
            for (std::size_t a = 0; a < calc._molecule.natoms; ++a)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                             std::format("{:5d}{:14.8f}{:14.8f}{:14.8f}",
                                                         static_cast<int>(calc._molecule.atomic_numbers[a]),
                                                         calc._molecule._standard(a, 0) * BOHR_TO_ANGSTROM,
                                                         calc._molecule._standard(a, 1) * BOHR_TO_ANGSTROM,
                                                         calc._molecule._standard(a, 2) * BOHR_TO_ANGSTROM));
        }

        // The path in path order (backward reversed, then the TS, then forward)
        // and each direction's minimum.
        void log_report(const IrcResult &out)
        {
            using HartreeFock::Logger::logging;
            HartreeFock::Logger::blank();
            logging(HartreeFock::LogLevel::Info, "IRC Path :",
                    "s in amu^1/2 Bohr (mass-weighted arc length from the TS, negative backward)");
            logging(HartreeFock::LogLevel::Info, "",
                    std::format("{:>9} {:>6} {:>12} {:>18} {:>14} {:>11}", "direction", "point", "s", "E (Eh)",
                                "E - E_TS", "max|g|"));
            std::vector<const Point *> order;
            for (auto it = out.points.rbegin(); it != out.points.rend(); ++it)
                if (it->direction < 0)
                    order.push_back(&*it);
            for (const auto &p : out.points)
                if (p.direction >= 0)
                    order.push_back(&p);
            for (const Point *p : order)
                logging(HartreeFock::LogLevel::Info, "",
                        std::format("{:>9} {:>6} {:>12.5f} {:>18.10f} {:>14.6e} {:>11.3e}",
                                    p->direction > 0 ? "forward" : p->direction < 0 ? "backward" : "TS", p->point,
                                    p->arc, p->energy, p->energy - out.ts_energy, p->grad_max));
            for (std::size_t i = 0; i < out.endpoints.size(); ++i)
            {
                const Point &e = out.endpoints[i];
                logging(HartreeFock::LogLevel::Info, "IRC Minimum :",
                        std::format("{} E = {:.10f} Eh   E - E_TS = {:+.6e} Eh   ({} optimizer steps, {})",
                                    e.direction > 0 ? "forward " : "backward", e.energy, e.energy - out.ts_energy,
                                    e.point, out.endpoint_converged[i] ? "converged" : "NOT converged"));
            }
            HartreeFock::Logger::blank();
        }

        // The minimizer of gᵀΔ + ½ ΔᵀHΔ on |p + Δ| = r, as y = p + Δ: the
        // stationarity condition g + H(y − p) = λ y gives y(λ) = (H − λ)⁻¹(Hp − g),
        // and the minimum has λ below H's lowest eigenvalue, where |y(λ)| rises
        // monotonically to infinity: one root, by bisection. If the right-hand
        // side has no component along the lowest eigenvector (the hard case), λ
        // is that eigenvalue and the missing length goes along it.
        Eigen::VectorXd sphere_minimum(const Eigen::MatrixXd &H, const Eigen::VectorXd &g, const Eigen::VectorXd &p,
                                       double r)
        {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (H + H.transpose()));
            const Eigen::VectorXd &b = es.eigenvalues();
            const Eigen::MatrixXd &Q = es.eigenvectors();
            const Eigen::VectorXd c = Q.transpose() * (H * p - g);
            const auto norm_at = [&](double lambda) { return (c.array() / (b.array() - lambda)).matrix().norm(); };
            const double scale = std::max(1.0, std::abs(b(0)));
            if (std::abs(c(0)) > 1e-12 * std::max(1.0, c.norm()) || norm_at(b(0) - 1e-12 * scale) > r)
            {
                double hi = b(0) - 1e-14 * scale, lo = b(0) - c.norm() / r - 1e-12 * scale;
                for (int it = 0; it < 200 && hi - lo > 1e-15 * std::max(1.0, std::abs(lo)); ++it)
                {
                    const double mid = 0.5 * (lo + hi);
                    (norm_at(mid) > r ? hi : lo) = mid;
                }
                const double lambda = 0.5 * (lo + hi);
                return Q * (c.array() / (b.array() - lambda)).matrix();
            }
            Eigen::VectorXd y = Eigen::VectorXd::Zero(b.size());
            for (Eigen::Index i = 1; i < b.size(); ++i)
                y(i) = c(i) / (b(i) - b(0));
            const double rest = y.squaredNorm();
            y(0) = std::sqrt(std::max(0.0, r * r - rest));
            if (Q.col(0).dot(p) < 0.0)
                y(0) = -y(0); // the side the current point is on
            return Q * y;
        }
    } // namespace

    std::expected<IrcResult, std::string> run_irc(HartreeFock::Calculator &calc, const GradientRunner &gradient_runner,
                                                  const HartreeFock::Freq::HessianResult &ts)
    {
        const auto &mol = calc._molecule;
        const Eigen::Index natoms = static_cast<Eigen::Index>(mol.natoms), n3 = 3 * natoms;
        const auto &opt = calc._geometry;
        const double step = opt._irc_step, r = 0.5 * step, grad_tol = calc._geomopt_grad_tol;
        if (ts.hessian.rows() != n3 || ts.hessian.cols() != n3)
            return std::unexpected("IRC: the TS Hessian is not 3N × 3N");
        auto mode = saddle_mode(ts);
        if (!mode)
            return std::unexpected("the IRC start " + mode.error());

        Eigen::VectorXd masses(natoms), sq(n3);
        for (Eigen::Index a = 0; a < natoms; ++a)
        {
            masses(a) = mol.atomic_masses[a];
            sq.segment(3 * a, 3).setConstant(std::sqrt(masses(a)));
        }
        // Mass-weighted Cartesians x = M^½ R and gradients M^-½ g.
        const auto x_of = [&](const Eigen::MatrixXd &R) { return Eigen::VectorXd(R.reshaped<Eigen::RowMajor>().cwiseProduct(sq)); };
        const auto set_x = [&](const Eigen::VectorXd &x) {
            const Eigen::VectorXd R = x.cwiseQuotient(sq);
            calc._molecule.set_standard_from_bohr(Eigen::MatrixXd(R.reshaped<Eigen::RowMajor>(natoms, 3)));
        };
        const Eigen::MatrixXd R_ts = mol._standard;
        const Eigen::VectorXd x_ts = x_of(R_ts);
        const Eigen::MatrixXd H_ts = ts.hessian.array() / (sq * sq.transpose()).array();

        // One gradient evaluation at x: E, the projected mass-weighted gradient,
        // and max|g| in Cartesians (the convergence measure of every optimizer).
        struct Eval
        {
            double E = 0.0, gmax = 0.0;
            Eigen::VectorXd g;
            Eigen::MatrixXd V; // internal mass-weighted displacements at x
        };
        const auto evaluate = [&](const Eigen::VectorXd &x) -> std::expected<Eval, std::string> {
            set_x(x);
            auto g = gradient_runner(calc);
            if (!g)
                return std::unexpected(g.error());
            Eval e;
            e.E = calc.current_total_energy();
            e.gmax = g->cwiseAbs().maxCoeff();
            e.V = internal_displacement_basis(calc._molecule._standard, masses);
            e.g = e.V * (e.V.transpose() * g->cwiseQuotient(sq));
            return e;
        };

        Eigen::Index sign_component = 0;
        mode->cwiseAbs().maxCoeff(&sign_component);

        IrcResult out;
        auto at_ts = evaluate(x_ts);
        if (!at_ts)
            return std::unexpected("IRC at the TS: " + at_ts.error());
        out.ts_energy = at_ts->E;
        out.points.push_back(Point{0, 0, 0.0, at_ts->E, at_ts->gmax, R_ts});
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "IRC :",
            std::format("GS2 from the TS, E = {:.10f} Eh, step {:.4f} amu^1/2 Bohr, at most {} points per direction; "
                        "forward is the imaginary mode with its largest mass-weighted component positive "
                        "(component {} of 3N)",
                        out.ts_energy, step, opt._irc_max_points, sign_component + 1));

        using Dir = HartreeFock::OptionsGeometry::IrcDirection;
        std::vector<int> directions;
        if (opt._irc_direction != Dir::Backward)
            directions.push_back(+1);
        if (opt._irc_direction != Dir::Forward)
            directions.push_back(-1);

        for (const int d : directions)
        {
            const std::string name = d > 0 ? "forward" : "backward";
            Eigen::MatrixXd H = H_ts;
            Eigen::VectorXd x = x_ts, g = at_ts->g;
            Eigen::VectorXd x_last = x_ts, g_last = at_ts->g; // the last evaluation, for Bofill
            double E = out.ts_energy, arc = 0.0;
            std::string why = std::format("{} points", opt._irc_max_points);
            Eigen::VectorXd x_end = x_ts;
            for (int k = 1; k <= opt._irc_max_points; ++k)
            {
                // Pivot half a step down the path, first guess a full step.
                const Eigen::VectorXd u = k == 1 ? Eigen::VectorXd(d * *mode) : Eigen::VectorXd(-g.normalized());
                const Eigen::VectorXd pivot = x + r * u;
                Eigen::VectorXd y = x + step * u;
                Eval e;
                double sin_theta = 1.0;
                int micro = 0;
                for (; micro < 30; ++micro)
                {
                    auto ev = evaluate(y);
                    if (!ev)
                        return std::unexpected(std::format("IRC {} point {}: {}", name, k, ev.error()));
                    e = std::move(*ev);
                    bofill_update(H, y - x_last, e.g - g_last);
                    x_last = y;
                    g_last = e.g;
                    const Eigen::VectorXd p = y - pivot;
                    const double gn = e.g.norm();
                    sin_theta = gn > 0.0 ? (e.g - e.g.dot(p.normalized()) * p.normalized()).norm() / gn : 0.0;
                    if (sin_theta <= 1e-3)
                        break;
                    // The next point on the sphere, in the internal displacements.
                    const Eigen::MatrixXd &V = e.V;
                    const Eigen::VectorXd yr = sphere_minimum(V.transpose() * H * V, V.transpose() * e.g,
                                                              V.transpose() * p, r);
                    y = pivot + V * yr;
                }
                // Near a minimum the lowest point on the sphere is the last
                // point itself, which lies on it too: the path has turned back.
                if ((y - x).norm() < 0.5 * r)
                {
                    why = "the path turned back: the minimum is within one step";
                    break;
                }
                if (sin_theta > 1e-3)
                    HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, std::format("IRC {} {} :", name, k),
                                                 std::format("the hypersphere minimization stopped at sin(theta) = {:.2e}",
                                                             sin_theta));
                if (e.E > E)
                {
                    why = "the energy rose";
                    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, std::format("IRC {} {} :", name, k),
                                                 std::format("E = {:.10f} Eh rose above the last point's; "
                                                             "the direction stops at the last point",
                                                             e.E));
                    break;
                }
                arc += (y - x).norm();
                x = y;
                g = e.g;
                E = e.E;
                x_end = x;
                out.points.push_back(Point{d, k, d * arc, E, e.gmax, calc._molecule._standard});
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, std::format("IRC {} {} :", name, k),
                    std::format("s = {:+.5f}   E = {:.10f} Eh   E - E_TS = {:+.4e}   max|g| = {:.3e}   "
                                "{} gradient(s), sin(theta) = {:.1e}",
                                d * arc, E, E - out.ts_energy, e.gmax, micro + (micro < 30 ? 1 : 0), sin_theta));
                log_geometry(calc);
                if (e.gmax < grad_tol)
                {
                    why = "max|g| fell below geomopt_grad_tol";
                    break;
                }
            }
            const bool internal = calc._opt_coords == HartreeFock::OptCoords::Internal;
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, std::format("IRC {} :", name),
                                         std::format("path ends ({}); minimizing its last point ({})", why,
                                                     internal ? "IC-BFGS, opt_coords internal" : "L-BFGS"));

            set_x(x_end);
            auto minimum = internal ? run_geomopt_ic(calc, gradient_runner) : run_geomopt(calc, gradient_runner);
            if (!minimum)
                return std::unexpected(std::format("IRC {} endpoint minimization: {}", name, minimum.error()));
            out.endpoints.push_back(Point{d, minimum->iterations, 0.0, minimum->energy, minimum->grad_max,
                                          minimum->final_coords});
            out.endpoint_converged.push_back(minimum->converged);
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, std::format("IRC {} minimum :", name),
                                         std::format("E = {:.10f} Eh   E - E_TS = {:+.6e} Eh   max|g| = {:.3e}   {}",
                                                     minimum->energy, minimum->energy - out.ts_energy,
                                                     minimum->grad_max,
                                                     minimum->converged ? "converged" : "NOT converged"));
        }

        // Back to the TS, so the calculator publishes the saddle's energy and
        // gradient; then its frequencies and the path, which the moves cleared.
        if (auto back = evaluate(x_ts); !back)
            return std::unexpected("IRC, back at the TS: " + back.error());
        HartreeFock::Freq::store_hessian_result(calc, ts);
        calc._results.irc = out.points;
        calc._results.irc_endpoints = out.endpoints;
        log_report(out);
        return out;
    }
} // namespace HartreeFock::Opt
