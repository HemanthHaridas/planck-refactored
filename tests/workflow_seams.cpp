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
//   3. vibrational_analysis on the vinyl-alcohol transition state of a failing
//      CI run (#255's merge): its projector onto the vibrational subspace has
//      singular values exactly 1 and 0, on which Eigen 3.4's BDCSVD returned
//      NaN singular vectors, so every frequency was NaN. The frequencies must
//      be finite and the modes orthonormal.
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
    void check_vibrational_analysis_degenerate_projector()
    {
        HartreeFock::Calculator calc;
        auto &mol = calc._molecule;
        mol.natoms = 7;
        mol.atomic_numbers.resize(7);
        mol.atomic_numbers << 6, 6, 8, 1, 1, 1, 1;
        mol.atomic_masses.resize(7);
        mol.atomic_masses << 12.011, 12.011, 15.999, 1.008, 1.008, 1.008, 1.008;
        // Bohr, to the last bit: the converged TS of CI run 51028849769 as
        // vibrational_analysis received it. The failure depends on the last
        // bits (the same geometry from 8-decimal Angstrom does not fail).
        Eigen::MatrixXd x(7, 3);
        x << -0.06675495329763026, -0.24444692124829873, -0.014478420162739031,
             2.6041682098298153, -0.11752442984813243, -0.013723398986906051,
             3.348604311542839, 2.2519314427136914, 0.11393823988964637,
             0.88645965913673219, 2.5005049777975965, 0.50719417705460834,
             -1.0773170088469659, -1.8707634599583391, 0.72421748726864421,
             -0.91001721177345207, 0.51796045701265503, -1.7446128838855599,
             4.002083454021232, -1.6203674541025836, -0.044966732334136311;
        mol.set_standard_from_bohr(x);
        calc.sync_coordinate_frames_from_standard();
        // Any symmetric Hessian will do: the defect was in the projector.
        Eigen::MatrixXd A = Eigen::MatrixXd::Random(21, 21);
        HartreeFock::Freq::HessianResult result;
        result.hessian = A * A.transpose();
        HartreeFock::Freq::vibrational_analysis(result, calc);
        if (result.n_vib != 15)
            fail("vibrational_analysis: expected 15 vibrational modes, got " + std::to_string(result.n_vib));
        if (!result.frequencies.allFinite())
            fail("vibrational_analysis: non-finite frequencies on the degenerate projector");
        const Eigen::MatrixXd &L = result.mass_weighted_modes;
        if (!L.allFinite() || (L.transpose() * L - Eigen::MatrixXd::Identity(L.cols(), L.cols())).cwiseAbs().maxCoeff() > 1e-10)
            fail("vibrational_analysis: mass-weighted modes are not orthonormal");
    }
} // namespace

int main()
{
    check_hessian();
    check_vibrational_analysis_degenerate_projector();
    check_hessian_failures();
    check_internal_fallback_keeps_runner();
    if (!g_ok)
        return 1;
    std::cout << "PASS: workflow_seams\n";
    return 0;
}
