// The transition-state search's parts on model problems (docs/IRC_SCOPE.md
// step 1): Bofill's secant condition, the internal displacement basis, and
// P-RFO converging to the known saddle of a rotation-invariant three-atom
// surface. No integrals: the "gradient runner" is the model surface.
#include "opt/geomopt.h"

#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace
{
    int failures = 0;
    void check(bool ok, const char *what)
    {
        std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    }

    // E = ½ k_s q_s² − a q_a² + b q_a⁴ + ½ k_θ (θ − θ₀)², with the two bond
    // lengths r₁ = |x₁ − x₂|, r₂ = |x₃ − x₂| giving q_s = (r₁ + r₂)/2 − r₀ and
    // q_a = (r₁ − r₂)/2. Saddle at q_s = q_a = 0, θ = θ₀ with E = 0; minima at
    // q_a = ±√(a / 2b).
    constexpr double ks = 0.6, a = 0.1, b = 0.5, kt = 0.3, r0 = 1.8, t0 = 1.9;

    double energy(const Eigen::VectorXd &x)
    {
        const Eigen::Vector3d x1 = x.segment<3>(0), x2 = x.segment<3>(3), x3 = x.segment<3>(6);
        const double r1 = (x1 - x2).norm(), r2 = (x3 - x2).norm();
        const double t = std::acos((x1 - x2).dot(x3 - x2) / (r1 * r2));
        const double qs = 0.5 * (r1 + r2) - r0, qa = 0.5 * (r1 - r2);
        return 0.5 * ks * qs * qs - a * qa * qa + b * qa * qa * qa * qa + 0.5 * kt * (t - t0) * (t - t0);
    }

    Eigen::VectorXd gradient(const Eigen::VectorXd &x)
    {
        constexpr double h = 1e-5;
        Eigen::VectorXd g(x.size());
        for (Eigen::Index i = 0; i < x.size(); ++i)
        {
            Eigen::VectorXd p = x, m = x;
            p[i] += h;
            m[i] -= h;
            g[i] = (energy(p) - energy(m)) / (2 * h);
        }
        return g;
    }

    Eigen::VectorXd flat(const Eigen::MatrixXd &xyz)
    {
        return xyz.transpose().reshaped();
    }

    void test_bofill()
    {
        Eigen::MatrixXd H(3, 3);
        H << -0.4, 0.1, 0.0, 0.1, 0.8, 0.2, 0.0, 0.2, 0.5;
        const Eigen::Vector3d s(0.1, -0.05, 0.02), y(-0.03, -0.02, 0.01);
        Eigen::MatrixXd Hn = H;
        HartreeFock::Opt::bofill_update(Hn, s, y);
        check((Hn * s - y).norm() < 1e-14, "Bofill satisfies the secant condition H s = y");
        check((Hn - Hn.transpose()).norm() < 1e-14, "Bofill keeps H symmetric");
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hn);
        check(es.eigenvalues()[0] < 0.0, "Bofill keeps the negative eigenvalue (BFGS would not)");
    }

    void test_basis()
    {
        Eigen::MatrixXd bent(3, 3), linear(3, 3);
        bent << 0.0, 0.0, 0.0, 1.8, 0.0, 0.0, 2.3, 1.7, 0.0;
        linear << 0.0, 0.0, 0.0, 0.0, 0.0, 1.8, 0.0, 0.0, 3.6;
        const Eigen::MatrixXd vb = HartreeFock::Opt::internal_displacement_basis(bent);
        const Eigen::MatrixXd vl = HartreeFock::Opt::internal_displacement_basis(linear);
        check(vb.cols() == 3, "bent triatomic: 3N - 6 = 3 internal displacements");
        check(vl.cols() == 4, "linear triatomic: 3N - 5 = 4 internal displacements");
        check((vb.transpose() * vb - Eigen::MatrixXd::Identity(3, 3)).norm() < 1e-12, "the basis is orthonormal");
        // A rigid translation and an infinitesimal rotation have no component in it.
        Eigen::VectorXd tx = Eigen::VectorXd::Zero(9), rz = Eigen::VectorXd::Zero(9);
        for (int i = 0; i < 3; ++i)
        {
            tx[3 * i] = 1.0;
            rz[3 * i] = -bent(i, 1);
            rz[3 * i + 1] = bent(i, 0);
        }
        check((vb.transpose() * tx).norm() < 1e-12 && (vb.transpose() * rz).norm() < 1e-12,
              "translations and rotations are projected out");
    }

    void test_saddle_search()
    {
        HartreeFock::Calculator calc;
        calc._molecule.natoms = 3;
        calc._molecule.atomic_numbers = Eigen::VectorXi::Constant(3, 1);
        // A start off the saddle in every coordinate, still on the concave side
        // of q_a (|q_a| below the inflection at √(a / 6b) ≈ 0.18).
        const double r1 = r0 + 0.25, r2 = r0 + 0.05, t = t0 + 0.15;
        calc._molecule._standard.resize(3, 3);
        calc._molecule._standard << r1, 0.0, 0.0, 0.0, 0.0, 0.0, r2 * std::cos(t), r2 * std::sin(t), 0.0;
        calc._geomopt_grad_tol = 1e-7;
        calc._geomopt_max_iter = 50;

        const HartreeFock::Opt::GradientRunner runner =
            [](HartreeFock::Calculator &c) -> std::expected<Eigen::VectorXd, std::string> {
            const Eigen::VectorXd x = flat(c._molecule._standard);
            c._results.total_energy = energy(x);
            const Eigen::VectorXd g = gradient(x);
            c._results.gradient = g.reshaped(3, 3).transpose();
            return g;
        };

        // The exact Hessian at the start, by central differences of the gradient.
        const Eigen::VectorXd x0 = flat(calc._molecule._standard);
        Eigen::MatrixXd H0(9, 9);
        for (int j = 0; j < 9; ++j)
        {
            Eigen::VectorXd p = x0, m = x0;
            p[j] += 1e-4;
            m[j] -= 1e-4;
            H0.col(j) = (gradient(p) - gradient(m)) / 2e-4;
        }

        auto result = HartreeFock::Opt::run_tsopt(calc, runner, H0);
        check(result.has_value(), "run_tsopt returns");
        if (!result)
            return;
        const Eigen::VectorXd x = flat(result->final_coords);
        const double s1 = (x.segment<3>(0) - x.segment<3>(3)).norm(), s2 = (x.segment<3>(6) - x.segment<3>(3)).norm();
        std::printf("  converged=%d steps=%d E=%.3e r1-r0=%.2e r2-r0=%.2e\n", result->converged, result->iterations,
                    result->energy, s1 - r0, s2 - r0);
        check(result->converged, "P-RFO converges");
        check(std::abs(result->energy) < 1e-10, "to the saddle's energy (0)");
        check(std::abs(s1 - r0) < 1e-5 && std::abs(s2 - r0) < 1e-5, "with both bonds at r0 (q_a = 0, not a minimum)");
    }
} // namespace

int main()
{
    test_bofill();
    test_basis();
    test_saddle_search();
    std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
