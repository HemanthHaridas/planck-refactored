#include "populations/polarizability.h"

#include <array>
#include <cmath>
#include <format>
#include <memory>

#include "basis/spherical.h"
#include "dft/response_gmres.h"
#include "io/logging.h"
#include "populations/multipole.h"
#include "post_hf/orbital_hessian.h"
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

double HartreeFock::Properties::laser_frequency(const HartreeFock::Calculator &calculator)
{
    // ω = 1e7/λ[nm] cm⁻¹, × hc in Hartree per cm⁻¹ (CODATA 2018).
    constexpr double CM_INV_TO_HARTREE = 4.556335252912e-6;
    const double lambda = calculator._output._laser_wavelength_nm;
    return lambda > 0.0 ? 1.0e7 / lambda * CM_INV_TO_HARTREE : 0.0;
}

HartreeFock::Properties::SpinResponseSolver HartreeFock::Properties::frequency_response_solver(
    const ResponsePair &pair, double omega)
{
    return [pair, omega](const Eigen::MatrixXd &Da, const Eigen::MatrixXd &Db)
               -> std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
    {
        // Packed a-major: element (a, i) at a*n_occ + i, the column-major
        // storage of the n_occ × n_virt transpose.
        const Eigen::Index nova = static_cast<Eigen::Index>(pair.n_virt_a) * pair.n_occ_a;
        const Eigen::Index novb = pair.restricted ? 0 : static_cast<Eigen::Index>(pair.n_virt_b) * pair.n_occ_b;
        const Eigen::Index n = nova + novb;
        if (pair.diagonal.size() != n)
            return std::unexpected("dynamic response: operator size does not match the rotations.");
        Eigen::VectorXd b = Eigen::VectorXd::Zero(2 * n);
        const Eigen::MatrixXd Dat = Da.transpose();
        b.head(nova) = -Eigen::Map<const Eigen::VectorXd>(Dat.data(), nova);
        if (novb)
        {
            const Eigen::MatrixXd Dbt = Db.transpose();
            b.segment(nova, novb) = -Eigen::Map<const Eigen::VectorXd>(Dbt.data(), novb);
        }
        const DFT::Response::Action action =
            [&](const Eigen::VectorXd &x) -> std::expected<Eigen::VectorXd, std::string>
        {
            auto p = pair.plus(x.head(n));
            if (!p)
                return std::unexpected(p.error());
            auto m = pair.minus(x.tail(n));
            if (!m)
                return std::unexpected(m.error());
            Eigen::VectorXd y(2 * n);
            y.head(n) = *p - omega * x.tail(n);
            y.tail(n) = *m - omega * x.head(n);
            return y;
        };
        Eigen::VectorXd diag(2 * n);
        diag << pair.diagonal, pair.diagonal;
        auto solve = DFT::Response::gmres(action, b, diag, 1e-10, 40, 400);
        if (!solve)
            return std::unexpected("dynamic response: " + solve.error());
        if (!solve->converged)
            return std::unexpected(std::format(
                "dynamic response: GMRES did not converge at omega = {:.6f} a.u. (iterations={}, residual={:.3e}); "
                "the laser frequency may be near an excitation.",
                omega, solve->iterations, solve->true_residuals.back()));
        Eigen::MatrixXd Ua = Eigen::Map<const Eigen::MatrixXd>(solve->x.data(), pair.n_occ_a, pair.n_virt_a).transpose();
        if (pair.restricted)
            return std::pair{Ua, Ua};
        Eigen::MatrixXd Ub =
            Eigen::Map<const Eigen::MatrixXd>(solve->x.data() + nova, pair.n_occ_b, pair.n_virt_b).transpose();
        return std::pair{std::move(Ua), std::move(Ub)};
    };
}

std::expected<Eigen::Matrix3d, std::string> HartreeFock::Properties::compute_scf_polarizability(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    const auto &scf = calculator._info._scf;
    const int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
    const int n_alpha = (n_electrons + static_cast<int>(calculator._molecule.multiplicity) - 1) / 2;
    if (const double omega = laser_frequency(calculator); omega > 0.0)
    {
        // The SCF's own (A + B) and (A − B) (OrbitalHessian, exact or fitted).
        const int n_beta = n_electrons - n_alpha;
        const auto hessian = std::make_shared<const HartreeFock::Correlation::OrbitalHessian>(
            !scf.is_uhf ? HartreeFock::Correlation::OrbitalHessian::rhf(
                              calculator, shell_pairs, scf.alpha.mo_coefficients, scf.alpha.mo_energies, n_electrons / 2)
                        : HartreeFock::Correlation::OrbitalHessian::uhf(
                              calculator, shell_pairs, scf.alpha.mo_coefficients, scf.beta.mo_coefficients,
                              scf.alpha.mo_energies, scf.beta.mo_energies, n_alpha, n_beta));
        const auto finite = [](Eigen::VectorXd y) -> std::expected<Eigen::VectorXd, std::string>
        {
            if (!y.allFinite())
                return std::unexpected("orbital Hessian action failed");
            return y;
        };
        ResponsePair pair;
        pair.plus = [hessian, finite](const Eigen::VectorXd &x) { return finite((*hessian)(x)); };
        pair.minus = [hessian, finite](const Eigen::VectorXd &x) { return finite(hessian->minus(x)); };
        pair.diagonal = hessian->diagonal();
        pair.restricted = !scf.is_uhf;
        const int nmo_a = static_cast<int>(scf.alpha.mo_coefficients.cols());
        pair.n_occ_a = pair.restricted ? n_electrons / 2 : n_alpha;
        pair.n_virt_a = nmo_a - pair.n_occ_a;
        pair.n_occ_b = pair.restricted ? pair.n_occ_a : n_beta;
        pair.n_virt_b = static_cast<int>(scf.beta.mo_coefficients.cols()) - pair.n_occ_b;
        return polarizability_from_response(calculator, shell_pairs, frequency_response_solver(pair, omega));
    }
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

    const double omega = laser_frequency(calculator);
    HartreeFock::Logger::logging(
        HartreeFock::LogLevel::Info, "Polarizability :",
        (omega > 0.0 ? std::format("dynamic (omega = {:.6f} a.u., {:.1f} nm), ", omega,
                                   calculator._output._laser_wavelength_nm)
                     : std::string("static, ")) +
            method + ", a.u., SCF frame");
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
