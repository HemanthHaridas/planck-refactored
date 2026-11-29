#include "populations/polarizability.h"

#include <array>
#include <cmath>
#include <format>

#include "basis/spherical.h"
#include "io/logging.h"
#include "populations/multipole.h"
#include "post_hf/rhf_response.h"
#include "post_hf/uhf_response.h"

std::expected<Eigen::Matrix3d, std::string> HartreeFock::Properties::polarizability_from_response(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const SpinResponseSolver &solve)
{
    if (!calculator._info._is_converged)
        return std::unexpected("polarizability: the SCF did not converge.");
    if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
        return std::unexpected("polarizability: ROHF is not supported (no ROHF orbital Hessian).");

    // Dipole integrals in the working basis (the origin drops out of α).
    const auto cart = HartreeFock::ObaraSaika::_compute_multipole_matrices(
        shell_pairs, calculator._shells.nbasis());

    // A restricted reference is the unrestricted one with equal spins: the
    // field is a singlet perturbation, so U^α = U^β and −2 Σ_σ gives −4.
    const auto &scf = calculator._info._scf;
    const bool restricted = !scf.is_uhf;
    const int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
    const int n_alpha = restricted ? n_electrons / 2
                                   : (n_electrons + static_cast<int>(calculator._molecule.multiplicity) - 1) / 2;
    const int n_beta = n_electrons - n_alpha;
    const Eigen::MatrixXd &Ca = scf.alpha.mo_coefficients;
    const Eigen::MatrixXd &Cb = restricted ? scf.alpha.mo_coefficients : scf.beta.mo_coefficients;
    const auto vo = [](const Eigen::MatrixXd &C, int n_occ, const Eigen::MatrixXd &M) -> Eigen::MatrixXd
    { return C.rightCols(C.cols() - n_occ).transpose() * M * C.leftCols(n_occ); };

    std::array<Eigen::MatrixXd, 3> Da, Db;
    for (int k = 0; k < 3; ++k)
    {
        auto w = HartreeFock::BasisFunctions::to_working(calculator._shells, cart.dipole[static_cast<std::size_t>(k)]);
        if (!w)
            return std::unexpected("polarizability: " + w.error());
        Da[static_cast<std::size_t>(k)] = vo(Ca, n_alpha, *w);
        Db[static_cast<std::size_t>(k)] = vo(Cb, n_beta, *w);
    }

    Eigen::Matrix3d alpha = Eigen::Matrix3d::Zero();
    for (int l = 0; l < 3; ++l)
    {
        auto U = solve(Da[static_cast<std::size_t>(l)], Db[static_cast<std::size_t>(l)]);
        if (!U)
            return std::unexpected("polarizability: " + U.error());
        for (int k = 0; k < 3; ++k)
            alpha(k, l) = -2.0 * ((Da[static_cast<std::size_t>(k)].array() * U->first.array()).sum() +
                                  (Db[static_cast<std::size_t>(k)].array() * U->second.array()).sum());
    }

    // Exactly symmetric in exact arithmetic; the solver tolerance (1e-10)
    // leaves a residual asymmetry far below the printed digits.
    return (0.5 * (alpha + alpha.transpose())).eval();
}

std::expected<Eigen::Matrix3d, std::string> HartreeFock::Properties::compute_scf_polarizability(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    const auto &scf = calculator._info._scf;
    const int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
    const int n_alpha = (n_electrons + static_cast<int>(calculator._molecule.multiplicity) - 1) / 2;
    // Both CPHF solvers solve A z = −rhs, so z = U for rhs = (D_l)_vo.
    const SpinResponseSolver solve =
        [&](const Eigen::MatrixXd &Da, const Eigen::MatrixXd &Db)
        -> std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
    {
        if (!scf.is_uhf)
        {
            auto U = HartreeFock::Correlation::solve_rhf_cphf(
                calculator, shell_pairs, scf.alpha.mo_coefficients, scf.alpha.mo_energies, Da);
            if (!U)
                return std::unexpected(U.error());
            return std::pair{*U, *U};
        }
        auto U = HartreeFock::Correlation::solve_uhf_cphf(
            calculator, shell_pairs, scf.alpha.mo_coefficients, scf.beta.mo_coefficients,
            scf.alpha.mo_energies, scf.beta.mo_energies, n_alpha, n_electrons - n_alpha, Da, Db);
        if (!U)
            return std::unexpected(U.error());
        return std::pair{std::move(U->alpha), std::move(U->beta)};
    };
    return polarizability_from_response(calculator, shell_pairs, solve);
}

void HartreeFock::Properties::log_polarizability(
    HartreeFock::Calculator &calculator,
    const std::expected<Eigen::Matrix3d, std::string> &alpha,
    const std::string &method)
{
    if (!alpha)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Polarizability :",
                                     "Unavailable: " + alpha.error());
        HartreeFock::Logger::blank();
        return;
    }
    const Eigen::Matrix3d &A = *alpha;
    calculator._polarizability = A;
    calculator._have_polarizability = true;

    const double iso = A.trace() / 3.0;
    const double aniso = std::sqrt(0.5 * ((A(0, 0) - A(1, 1)) * (A(0, 0) - A(1, 1)) +
                                          (A(1, 1) - A(2, 2)) * (A(1, 1) - A(2, 2)) +
                                          (A(2, 2) - A(0, 0)) * (A(2, 2) - A(0, 0)) +
                                          6.0 * (A(0, 1) * A(0, 1) + A(1, 2) * A(1, 2) + A(0, 2) * A(0, 2))));

    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Polarizability :",
                                 "static, " + method + ", a.u., SCF frame");
    for (int k = 0; k < 3; ++k)
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, std::format("  alpha_{} :", "xyz"[k]),
                                     std::format("{:16.8f} {:16.8f} {:16.8f}", A(k, 0), A(k, 1), A(k, 2)));
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "  Isotropic :", std::format("{:.8f} a.u.", iso));
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "  Anisotropy :", std::format("{:.8f} a.u.", aniso));
    HartreeFock::Logger::blank();
}

void HartreeFock::Properties::log_polarizability_report(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    log_polarizability(calculator, compute_scf_polarizability(calculator, shell_pairs), "SCF (CPHF)");
}
