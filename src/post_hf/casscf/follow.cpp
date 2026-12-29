#include "post_hf/casscf/follow.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <memory>

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include "io/logging.h"
#include "post_hf/casscf.h"
#include "post_hf/casscf/gradient.h"

namespace
{
    using HartreeFock::Calculator;

    // Two geometries carry the same solution when the core and active spaces
    // overlap at least this much (smallest singular value). Measured on C1 H2O2:
    // at least 0.977 on one solution after a 0.3 Bohr move, at most 0.05 between
    // two (docs/CASSCF_GRADIENTS_SCOPE.md).
    constexpr double kMinSubspaceOverlap = 0.8;
    // The same orbitals with another CI state: occupations or <S^2> jump.
    constexpr double kMaxOccupationChange = 0.5;
    constexpr double kMaxSpinChange = 0.1;

    struct Solution
    {
        Eigen::MatrixXd C;
        Eigen::VectorXd occupations;
        double s2 = 0.0;
        int n_core = 0, n_act = 0;
    };

    std::expected<Solution, std::string> current_solution(const Calculator &calc)
    {
        const auto &wfn = calc._results.mcscf;
        if (wfn.n_act == 0 || wfn.n_roots != 1 || !calc._results.have_cas_spin_s2 ||
            calc._results.cas_natural_occupations.size() != wfn.n_act)
            return std::unexpected("CASSCF across geometries: no converged state-specific CASSCF to follow.");
        return Solution{calc._cas_mo_coefficients, calc._results.cas_natural_occupations, calc._results.cas_spin_s2, wfn.n_core, wfn.n_act};
    }

    // C (C^T S C)^(-1/2): the same orbitals, orthonormal in the new overlap.
    std::expected<Eigen::MatrixXd, std::string> orthonormalized(const Eigen::MatrixXd &C, const Eigen::MatrixXd &S)
    {
        if (S.rows() != C.rows() || S.cols() != C.rows())
            return std::unexpected("CASSCF across geometries: the basis changed size.");
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(C.transpose() * S * C);
        if (eig.info() != Eigen::Success || eig.eigenvalues().minCoeff() < 1e-8)
            return std::unexpected("CASSCF across geometries: the previous orbitals are linearly dependent here.");
        return Eigen::MatrixXd(C * eig.operatorInverseSqrt());
    }

    double smallest_overlap(const Eigen::MatrixXd &A, const Eigen::MatrixXd &S, const Eigen::MatrixXd &B)
    {
        if (A.cols() == 0)
            return 1.0;
        return Eigen::JacobiSVD<Eigen::MatrixXd>(A.transpose() * S * B).singularValues().minCoeff();
    }

    // SCF, CASSCF started from `from`, the check that it is still that solution,
    // and the gradient, at the geometry in calc._molecule._standard.
    std::expected<Eigen::MatrixXd, std::string> follow_to_geometry(Calculator &calc, const Solution &from)
    {
        auto scf = HartreeFock::Opt::run_scf_at_geometry(calc, true);
        if (!scf)
            return std::unexpected(scf.error());
        auto start = orthonormalized(from.C, calc._overlap);
        if (!start)
            return std::unexpected(start.error());
        calc._cas_mo_coefficients = *start;
        if (auto res = HartreeFock::Correlation::run_casscf(calc, scf->shell_pairs); !res)
            return std::unexpected("CASSCF across geometries: " + res.error());

        const auto now = current_solution(calc);
        if (!now)
            return std::unexpected(now.error());
        const int nc = from.n_core, na = from.n_act;
        const double core = smallest_overlap(start->leftCols(nc), calc._overlap, now->C.leftCols(nc));
        const double active = smallest_overlap(start->middleCols(nc, na), calc._overlap, now->C.middleCols(nc, na));
        const double occupation = (now->occupations - from.occupations).cwiseAbs().maxCoeff();
        const double spin = std::abs(now->s2 - from.s2);
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "CASSCF Solution :",
            std::format("overlap with the last one: core {:.6f}, active {:.6f}; largest occupation change {:.6f}, <S^2> change {:.6f}",
                        core, active, occupation, spin));
        if (!(std::min(core, active) >= kMinSubspaceOverlap && occupation <= kMaxOccupationChange && spin <= kMaxSpinChange))
        {
            const std::string why = std::format(
                "CASSCF converged to a different solution at this geometry (core overlap {:.3f}, active overlap {:.3f}, "
                "occupation change {:.3f}, <S^2> change {:.3f}), so its energy and gradient do not belong to the same "
                "surface. Start closer to the target geometry, or choose an active space that stays well separated.",
                core, active, occupation, spin);
            // A line search retries a shorter step and may not repeat the reason.
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "CASSCF Solution :", why);
            return std::unexpected(why);
        }

        auto gradient = HartreeFock::Gradient::compute_casscf_gradient(calc, scf->shell_pairs);
        if (!gradient)
            return std::unexpected(gradient.error());
        calc._results.gradient = *gradient;
        return gradient;
    }
} // namespace

std::expected<HartreeFock::Opt::GradientRunner, std::string> HartreeFock::Correlation::casscf_gradient_runner(
    const HartreeFock::Calculator &calc)
{
    auto start = current_solution(calc);
    if (!start)
        return std::unexpected(start.error());
    const auto last = std::make_shared<Solution>(std::move(*start));
    return [last](HartreeFock::Calculator &c) -> std::expected<Eigen::VectorXd, std::string>
    {
        auto gradient = follow_to_geometry(c, *last);
        if (!gradient)
            return std::unexpected(gradient.error());
        *last = *current_solution(c);
        // Atom-major: x0 y0 z0 x1 ...
        const Eigen::MatrixXd xyz = gradient->transpose();
        return Eigen::VectorXd(Eigen::Map<const Eigen::VectorXd>(xyz.data(), xyz.size()));
    };
}

std::expected<HartreeFock::Freq::HessianResult, std::string> HartreeFock::Correlation::compute_casscf_hessian(
    HartreeFock::Calculator &calc)
{
    auto reference = current_solution(calc);
    if (!reference)
        return std::unexpected(reference.error());
    return HartreeFock::Freq::compute_hessian(
        calc,
        [&reference](HartreeFock::Calculator &c) -> std::expected<HartreeFock::Freq::DisplacedResult, std::string>
        {
            auto gradient = follow_to_geometry(c, *reference);
            if (!gradient)
                return std::unexpected(gradient.error());
            return HartreeFock::Freq::DisplacedResult{std::move(*gradient), {}};
        },
        HartreeFock::Freq::DisplacedAtoms::All);
}
