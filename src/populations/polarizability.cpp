#include "populations/polarizability.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <memory>

#include "basis/spherical.h"
#include "base/response_gmres.h"
#include "io/logging.h"
#include "integrals/multipole.h"
#include "post_hf/orbital_hessian.h"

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

    // All three directions in one block solve.
    auto U = solve(std::vector<Eigen::MatrixXd>(Da.begin(), Da.end()),
                   std::vector<Eigen::MatrixXd>(Db.begin(), Db.end()));
    if (!U)
        return std::unexpected("polarizability: " + U.error());
    if (U->size() != 3)
        return std::unexpected("polarizability: the response solver returned the wrong number of directions.");
    Eigen::Matrix3d alpha = Eigen::Matrix3d::Zero();
    for (int l = 0; l < 3; ++l)
    {
        const auto &[Ua, Ub] = (*U)[static_cast<std::size_t>(l)];
        for (int k = 0; k < 3; ++k)
            alpha(k, l) = -2.0 * ((Da[static_cast<std::size_t>(k)].array() * Ua.array()).sum() +
                                  (Db[static_cast<std::size_t>(k)].array() * Ub.array()).sum());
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

namespace
{
    // Packed a-major: element (a, i) at a*n_occ + i, the column-major storage
    // of the n_occ × n_virt transpose; spins stacked [α | β], β absent when
    // restricted. Column l holds −(D_l)_vo.
    Eigen::MatrixXd pack_rhs(const HartreeFock::Properties::ResponsePair &pair,
                             const std::vector<Eigen::MatrixXd> &Da, const std::vector<Eigen::MatrixXd> &Db)
    {
        const Eigen::Index nova = static_cast<Eigen::Index>(pair.n_virt_a) * pair.n_occ_a;
        const Eigen::Index novb = pair.restricted ? 0 : static_cast<Eigen::Index>(pair.n_virt_b) * pair.n_occ_b;
        Eigen::MatrixXd B(nova + novb, static_cast<Eigen::Index>(Da.size()));
        for (std::size_t l = 0; l < Da.size(); ++l)
        {
            const Eigen::MatrixXd Dat = Da[l].transpose();
            B.col(static_cast<Eigen::Index>(l)).head(nova) = -Eigen::Map<const Eigen::VectorXd>(Dat.data(), nova);
            if (novb)
            {
                const Eigen::MatrixXd Dbt = Db[l].transpose();
                B.col(static_cast<Eigen::Index>(l)).tail(novb) = -Eigen::Map<const Eigen::VectorXd>(Dbt.data(), novb);
            }
        }
        return B;
    }

    std::pair<Eigen::MatrixXd, Eigen::MatrixXd> unpack_rotation(const HartreeFock::Properties::ResponsePair &pair,
                                                                const double *x)
    {
        Eigen::MatrixXd Ua = Eigen::Map<const Eigen::MatrixXd>(x, pair.n_occ_a, pair.n_virt_a).transpose();
        if (pair.restricted)
            return {Ua, Ua};
        const Eigen::Index nova = static_cast<Eigen::Index>(pair.n_virt_a) * pair.n_occ_a;
        Eigen::MatrixXd Ub = Eigen::Map<const Eigen::MatrixXd>(x + nova, pair.n_occ_b, pair.n_virt_b).transpose();
        return {std::move(Ua), std::move(Ub)};
    }
} // namespace

HartreeFock::Properties::SpinResponseSolver HartreeFock::Properties::static_response_solver(const ResponsePair &pair)
{
    return [pair](const std::vector<Eigen::MatrixXd> &Da, const std::vector<Eigen::MatrixXd> &Db)
               -> std::expected<std::vector<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>>, std::string>
    {
        const Eigen::MatrixXd B = pack_rhs(pair, Da, Db);
        if (pair.diagonal.size() != B.rows())
            return std::unexpected("static response: operator size does not match the rotations.");
        auto solve = DFT::Response::gmres_batch(pair.plus, B, pair.diagonal, 1e-10);
        if (!solve)
            return std::unexpected("static response: " + solve.error());
        if (!solve->converged)
            return std::unexpected(std::format(
                "static response: GMRES did not converge (iterations={}, residual={:.3e}).",
                *std::max_element(solve->iterations.begin(), solve->iterations.end()),
                *std::max_element(solve->residuals.begin(), solve->residuals.end())));
        std::vector<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>> U;
        for (Eigen::Index l = 0; l < B.cols(); ++l)
            U.push_back(unpack_rotation(pair, solve->x.col(l).data()));
        return U;
    };
}

std::expected<Eigen::MatrixXd, std::string> HartreeFock::Properties::solve_frequency_response(
    const ResponsePair &pair, double omega, const Eigen::MatrixXd &Bu)
{
        const Eigen::Index n = Bu.rows();
        if (pair.diagonal.size() != n)
            return std::unexpected("dynamic response: operator size does not match the rotations.");
        Eigen::MatrixXd B = Eigen::MatrixXd::Zero(2 * n, Bu.cols());
        B.topRows(n) = Bu;
        if (!pair.paired)
            return std::unexpected("dynamic response: the operator has no (A − B).");
        const BatchResponseAction action =
            [&](const Eigen::MatrixXd &X) -> std::expected<Eigen::MatrixXd, std::string>
        {
            auto pm = pair.paired(X.topRows(n), X.bottomRows(n));
            if (!pm)
                return std::unexpected(pm.error());
            Eigen::MatrixXd Y(2 * n, X.cols());
            Y.topRows(n) = pm->first - omega * X.bottomRows(n);
            Y.bottomRows(n) = pm->second - omega * X.topRows(n);
            return Y;
        };
        Eigen::VectorXd diag(2 * n);
        diag << pair.diagonal, pair.diagonal;
        auto solve = DFT::Response::gmres_batch(action, B, diag, 1e-10, 40, 400);
        if (!solve)
            return std::unexpected("dynamic response: " + solve.error());
        if (!solve->converged)
            return std::unexpected(std::format(
                "dynamic response: GMRES did not converge at omega = {:.6f} a.u. (iterations={}, residual={:.3e}); "
                "the laser frequency may be near an excitation.",
                omega, *std::max_element(solve->iterations.begin(), solve->iterations.end()),
                *std::max_element(solve->residuals.begin(), solve->residuals.end())));
        return std::move(solve->x);
}

HartreeFock::Properties::SpinResponseSolver HartreeFock::Properties::frequency_response_solver(
    const ResponsePair &pair, double omega)
{
    return [pair, omega](const std::vector<Eigen::MatrixXd> &Da, const std::vector<Eigen::MatrixXd> &Db)
               -> std::expected<std::vector<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>>, std::string>
    {
        auto x = solve_frequency_response(pair, omega, pack_rhs(pair, Da, Db));
        if (!x)
            return std::unexpected(x.error());
        std::vector<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>> U;
        for (Eigen::Index l = 0; l < x->cols(); ++l)
            U.push_back(unpack_rotation(pair, x->col(l).data()));
        return U;
    };
}

HartreeFock::Properties::ResponsePair HartreeFock::Properties::scf_response_pair(
    const HartreeFock::Calculator &calculator, const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    // The SCF's own (A + B) and (A − B) (OrbitalHessian, exact or fitted),
    // each action one batched integral pass for all columns.
    const auto &scf = calculator._info._scf;
    const int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
    const int n_alpha = (n_electrons + static_cast<int>(calculator._molecule.multiplicity) - 1) / 2;
    const int n_beta = n_electrons - n_alpha;
    const auto hessian = std::make_shared<const HartreeFock::Correlation::OrbitalHessian>(
        !scf.is_uhf ? HartreeFock::Correlation::OrbitalHessian::rhf(
                          calculator, shell_pairs, scf.alpha.mo_coefficients, scf.alpha.mo_energies, n_electrons / 2)
                    : HartreeFock::Correlation::OrbitalHessian::uhf(
                          calculator, shell_pairs, scf.alpha.mo_coefficients, scf.beta.mo_coefficients,
                          scf.alpha.mo_energies, scf.beta.mo_energies, n_alpha, n_beta));
    const auto finite = [](Eigen::MatrixXd Y) -> std::expected<Eigen::MatrixXd, std::string>
    {
        if (!Y.allFinite())
            return std::unexpected("orbital Hessian action failed");
        return Y;
    };
    ResponsePair pair;
    pair.plus = [hessian, finite](const Eigen::MatrixXd &X) { return finite(hessian->apply(X)); };
    pair.paired = [hessian](const Eigen::MatrixXd &Xp, const Eigen::MatrixXd &Xm)
        -> std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
    {
        auto Y = hessian->apply_pair(Xp, Xm);
        if (!Y.first.allFinite() || !Y.second.allFinite())
            return std::unexpected("orbital Hessian action failed");
        return Y;
    };
    pair.diagonal = hessian->diagonal();
    pair.restricted = !scf.is_uhf;
    pair.n_occ_a = pair.restricted ? n_electrons / 2 : n_alpha;
    pair.n_virt_a = static_cast<int>(scf.alpha.mo_coefficients.cols()) - pair.n_occ_a;
    pair.n_occ_b = pair.restricted ? pair.n_occ_a : n_beta;
    pair.n_virt_b = static_cast<int>(scf.beta.mo_coefficients.cols()) - pair.n_occ_b;
    return pair;
}

std::expected<Eigen::Matrix3d, std::string> HartreeFock::Properties::compute_scf_polarizability(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    const ResponsePair pair = scf_response_pair(calculator, shell_pairs);
    const double omega = laser_frequency(calculator);
    return polarizability_from_response(
        calculator, shell_pairs, omega > 0.0 ? frequency_response_solver(pair, omega) : static_response_solver(pair));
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
    calculator._results.polarizability = A;
    calculator._results.have_polarizability = true;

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
