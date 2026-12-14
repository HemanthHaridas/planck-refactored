// Behavioural contracts of the displaced-geometry workflow seams (B3; the C4
// seams of docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md). A controlled runner
// stands in for the SCF and gradient, so these run without integrals:
//
//   1. compute_hessian(calc, runner):
//      - the semi-numerical Hessian of a quadratic potential is its force
//        constant matrix (central differences are exact there);
//      - every displacement starts from the reference densities, never from the
//        previous displacement's;
//      - the last evaluation is at the reference geometry, so the published
//        wavefunction and results are the reference's, and the coordinates are
//        back at the reference on return;
//      - a failing displacement, and a failing reference rebuild, propagate as
//        errors with the coordinates restored.
//   2. run_geomopt_ic with no internal coordinates (one atom) falls back to the
//      Cartesian optimizer with the caller's gradient runner, not the HF one.
//
// They replace the source-text routing checks that test_dh_workflow_audit.py
// carried for compute_hessian and the internal-coordinate fallback.

#include <Eigen/Dense>
#include <cmath>
#include <expected>
#include <iostream>
#include <string>
#include <vector>

#include "base/types.h"
#include "freq/hessian.h"
#include "opt/geomopt.h"

namespace
{
    bool g_ok = true;

    void fail(const std::string &msg)
    {
        std::cerr << "[FAIL] " << msg << '\n';
        g_ok = false;
    }

    // Water in Bohr, symmetry off: compute_hessian displaces every atom.
    HartreeFock::Calculator make_water()
    {
        HartreeFock::Calculator calc;
        auto &mol = calc._molecule;
        mol.natoms = 3;
        mol.atomic_numbers.resize(3);
        mol.atomic_numbers << 8, 1, 1;
        mol.atomic_masses.resize(3);
        mol.atomic_masses << 15.994915, 1.007825, 1.007825;
        Eigen::MatrixXd x(3, 3);
        x << 0.0, 0.0, 0.2214,
            0.0, 1.4309, -0.8857,
            0.0, -1.4309, -0.8857;
        mol.set_standard_from_bohr(x);
        calc.sync_coordinate_frames_from_standard();
        calc._hessian_step = 5e-3;
        return calc;
    }

    struct Call
    {
        Eigen::MatrixXd geometry;
        bool reference_densities;
    };

    // E = ½ (x - x0)ᵀ K (x - x0), x atom-major. Records each call, then writes
    // a wavefunction of its own, as an SCF would.
    struct QuadraticRunner
    {
        Eigen::MatrixXd x0;
        Eigen::MatrixXd K;
        Eigen::MatrixXd alpha, beta; // the reference densities
        std::vector<Call> calls;
        int fail_on_call = -1;       // 0-based; -1 never

        std::expected<HartreeFock::Freq::DisplacedResult, std::string> operator()(HartreeFock::Calculator &c)
        {
            const int index = static_cast<int>(calls.size());
            calls.push_back({c._molecule._standard,
                             c._info._scf.alpha.density == alpha && c._info._scf.beta.density == beta});
            c._info._scf.alpha.density = Eigen::MatrixXd::Constant(2, 2, 100.0 + index);
            c._info._scf.beta.density = Eigen::MatrixXd::Constant(2, 2, 200.0 + index);
            if (index == fail_on_call)
                return std::unexpected("controlled failure");
            Eigen::MatrixXd d = c._molecule._standard - x0;
            const Eigen::VectorXd flat = Eigen::Map<const Eigen::VectorXd>(
                Eigen::MatrixXd(d.transpose()).data(), d.size());
            const Eigen::VectorXd g = K * flat;
            c._results.total_energy = 0.5 * flat.dot(g);
            HartreeFock::Freq::DisplacedResult r;
            r.gradient = Eigen::Map<const Eigen::MatrixXd>(g.data(), 3, c._molecule.natoms).transpose();
            return r;
        }
    };

    QuadraticRunner make_runner(HartreeFock::Calculator &calc)
    {
        QuadraticRunner q;
        q.x0 = calc._molecule._standard;
        q.x0(1, 2) += 0.03; // the reference is off the minimum: non-zero gradient
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(9, 9);
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 9; ++j)
                A(i, j) = 0.05 * std::sin(1.0 + i + 3.0 * j);
        q.K = A * A.transpose() + Eigen::MatrixXd::Identity(9, 9) * 0.4;
        q.alpha = Eigen::MatrixXd::Constant(2, 2, 1.0);
        q.beta = Eigen::MatrixXd::Constant(2, 2, 2.0);
        calc._info._scf.alpha.density = q.alpha;
        calc._info._scf.beta.density = q.beta;
        return q;
    }

    void check_hessian()
    {
        HartreeFock::Calculator calc = make_water();
        const Eigen::MatrixXd reference = calc._molecule._standard;
        QuadraticRunner q = make_runner(calc);
        const HartreeFock::Freq::DisplacementRunner runner = std::ref(q);
        auto result = HartreeFock::Freq::compute_hessian(calc, runner);
        if (!result)
        {
            fail("hessian: " + result.error());
            return;
        }
        const double err = (result->hessian - q.K).cwiseAbs().maxCoeff();
        std::cout << "hessian: max|H - K| = " << err << ", " << q.calls.size() << " evaluations\n";
        if (err > 1e-9)
            fail("hessian: the central-difference Hessian is not the force constant matrix");
        if (q.calls.size() != 2 * 9 + 1)
            fail("hessian: expected 2·3N displacements plus one reference rebuild");
        for (std::size_t i = 0; i < q.calls.size(); ++i)
            if (!q.calls[i].reference_densities)
                fail("hessian: evaluation " + std::to_string(i) + " did not start from the reference densities");
        if (!q.calls.empty() && q.calls.back().geometry != reference)
            fail("hessian: the last evaluation is not at the reference geometry");
        if (calc._molecule._standard != reference || calc._molecule._coordinates != reference)
            fail("hessian: the coordinates are not back at the reference");
        // The published state is the reference rebuild's, the last call's.
        const double last = 100.0 + static_cast<double>(q.calls.size() - 1);
        if (calc._info._scf.alpha.density(0, 0) != last)
            fail("hessian: the published wavefunction is not the reference rebuild's");
        Eigen::MatrixXd d = reference - q.x0;
        const Eigen::VectorXd flat = Eigen::Map<const Eigen::VectorXd>(Eigen::MatrixXd(d.transpose()).data(), d.size());
        if (std::abs(calc._results.total_energy - 0.5 * flat.dot(q.K * flat)) > 1e-14)
            fail("hessian: the published energy is not the reference energy");
    }

    void check_hessian_failures()
    {
        for (const bool in_reference_rebuild : {false, true})
        {
            HartreeFock::Calculator calc = make_water();
            const Eigen::MatrixXd reference = calc._molecule._standard;
            QuadraticRunner q = make_runner(calc);
            q.fail_on_call = in_reference_rebuild ? 18 : 3; // the second displacement; the rebuild
            const HartreeFock::Freq::DisplacementRunner runner = std::ref(q);
            auto result = HartreeFock::Freq::compute_hessian(calc, runner);
            const std::string what = in_reference_rebuild ? "reference rebuild" : "displacement";
            if (result)
            {
                fail("hessian: a failing " + what + " returned a Hessian");
                continue;
            }
            if (result.error().find("controlled failure") == std::string::npos)
                fail("hessian: the " + what + " error was lost: " + result.error());
            if (in_reference_rebuild && result.error().find("reference restoration") == std::string::npos)
                fail("hessian: a failed reference rebuild is not named as such: " + result.error());
            if (calc._molecule._standard != reference)
                fail("hessian: a failing " + what + " left the coordinates displaced");
        }
    }

    void check_internal_fallback_keeps_runner()
    {
        HartreeFock::Calculator calc;
        auto &mol = calc._molecule;
        mol.natoms = 1;
        mol.atomic_numbers.resize(1);
        mol.atomic_numbers << 2;
        mol.atomic_masses.resize(1);
        mol.atomic_masses << 4.002602;
        Eigen::MatrixXd x(1, 3);
        x << 0.3, -0.2, 0.1;
        mol.set_standard_from_bohr(x);
        calc.sync_coordinate_frames_from_standard();

        int calls = 0;
        const HartreeFock::Opt::GradientRunner runner =
            [&](HartreeFock::Calculator &c) -> std::expected<Eigen::VectorXd, std::string>
        {
            ++calls;
            const Eigen::VectorXd r = c._molecule._standard.row(0).transpose();
            c._results.total_energy = 0.5 * r.squaredNorm();
            return r;
        };
        auto result = HartreeFock::Opt::run_geomopt_ic(calc, runner);
        if (!result)
        {
            fail("internal fallback: " + result.error());
            return;
        }
        if (calls == 0)
            fail("internal fallback: the caller's gradient runner was never called");
        if (!result->converged || calc._molecule._standard.norm() > 1e-3)
            fail("internal fallback: the optimizer did not reach the runner's minimum");
    }
} // namespace

int main()
{
    check_hessian();
    check_hessian_failures();
    check_internal_fallback_keeps_runner();
    if (!g_ok)
        return 1;
    std::cout << "PASS: workflow_seams\n";
    return 0;
}
