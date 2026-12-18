#include "post_hf/casscf/gradient.h"

#include <cmath>
#include <format>

#include <Eigen/Eigenvalues>

#include "basis/spherical.h"
#include "gradient/gradient.h"
#include "gradient/two_electron_gradient.h"

namespace
{
    // Largest |F - F^T| of the generalized Fock matrix the gradient accepts.
    // The formula assumes it is zero, and its error is first order in it; a
    // converged run is far below this.
    constexpr double kStationarityTolerance = 1e-4;
} // namespace

std::expected<Eigen::MatrixXd, std::string> HartreeFock::Gradient::compute_casscf_gradient(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    const auto &wfn = calc._results.mcscf;
    const Eigen::MatrixXd &C = calc._cas_mo_coefficients;
    const int nc = wfn.n_core, na = wfn.n_act, no = nc + na;
    if (na == 0)
        return std::unexpected("CASSCF gradient: no converged CASSCF densities at this geometry.");
    if (wfn.n_roots != 1)
        return std::unexpected("CASSCF gradient: state-averaged gradients need a response solve that is not implemented.");
    if (calc._mp2.use_ri)
        return std::unexpected("CASSCF gradient: RI-CASSCF gradients are not implemented.");
    const auto nb = static_cast<Eigen::Index>(calc.working_nbasis());
    const auto na2 = static_cast<Eigen::Index>(na) * na;
    if (C.rows() != nb || C.cols() != nb || wfn.generalized_fock.rows() != nb || wfn.generalized_fock.cols() != nb ||
        wfn.gamma.rows() != na || wfn.gamma.cols() != na || static_cast<Eigen::Index>(wfn.Gamma.size()) != na2 * na2)
        return std::unexpected("CASSCF gradient: the published densities do not match the basis and active space.");

    // Columns past the occupied ones are zero, so the virtual-occupied part of
    // F - F^T is the orbital gradient itself.
    const Eigen::MatrixXd &F = wfn.generalized_fock;
    const double residual = (F - F.transpose()).cwiseAbs().maxCoeff();
    if (!(residual <= kStationarityTolerance))
        return std::unexpected(std::format(
            "CASSCF gradient: the wavefunction is not stationary (|F - F^T| = {:.1e}, at most {:.0e} allowed); "
            "tighten tol_mcscf_grad.",
            residual, kStationarityTolerance));

    const auto Cc = C.leftCols(nc);
    const auto Ca = C.middleCols(nc, na);
    const auto Co = C.leftCols(no);
    const Eigen::MatrixXd D_active = Ca * wfn.gamma * Ca.transpose();
    const Eigen::MatrixXd D_total = 2.0 * Cc * Cc.transpose() + D_active;
    const Eigen::MatrixXd W = Co * (0.5 * (F + F.transpose())).topLeftCorner(no, no) * Co.transpose();

    // The integrals see only the part of the 2-RDM that is symmetric under
    // t <-> u, v <-> w and (tu) <-> (vw). As a matrix over pairs it is a sum of
    // at most na (na + 1) / 2 separable terms, so no nb^4 density is formed.
    const auto Gamma = [&](int t, int u, int v, int w)
    { return wfn.Gamma[((static_cast<std::size_t>(t) * na + u) * na + v) * na + w]; };
    Eigen::MatrixXd pairs(na2, na2);
    for (int t = 0; t < na; ++t)
        for (int u = 0; u < na; ++u)
            for (int v = 0; v < na; ++v)
                for (int w = 0; w < na; ++w)
                    pairs(t * na + u, v * na + w) =
                        0.125 * (Gamma(t, u, v, w) + Gamma(u, t, v, w) + Gamma(t, u, w, v) + Gamma(u, t, w, v) +
                                 Gamma(v, w, t, u) + Gamma(w, v, t, u) + Gamma(v, w, u, t) + Gamma(w, v, u, t));
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(pairs);
    if (eig.info() != Eigen::Success)
        return std::unexpected("CASSCF gradient: the active two-particle density could not be diagonalized.");

    const auto cartesian = [&](const Eigen::MatrixXd &M)
    { return HartreeFock::BasisFunctions::to_cartesian(calc._shells, M); };
    const auto D = cartesian(D_total), Da = cartesian(D_active), W_cart = cartesian(W);
    if (!D || !Da || !W_cart)
        return std::unexpected("CASSCF gradient: " + (!D ? D.error() : !Da ? Da.error() : W_cart.error()));

    // Term k contributes sign_k P^k (x) P^k, with |lambda_k| folded into P^k.
    // terms(k, pq) keeps one AO pair's terms contiguous.
    const Eigen::Index ncart = D->rows();
    std::vector<double> signs;
    std::vector<Eigen::MatrixXd> factors;
    for (Eigen::Index k = 0; k < na2; ++k)
    {
        const double lambda = eig.eigenvalues()(k);
        if (std::abs(lambda) < 1e-14)
            continue;
        Eigen::MatrixXd V(na, na);
        for (int t = 0; t < na; ++t)
            for (int u = 0; u < na; ++u)
                V(t, u) = eig.eigenvectors()(t * na + u, k);
        auto P = cartesian(std::sqrt(std::abs(lambda)) * Ca * V * Ca.transpose());
        if (!P)
            return std::unexpected("CASSCF gradient: " + P.error());
        signs.push_back(lambda > 0.0 ? 1.0 : -1.0);
        factors.push_back(std::move(*P));
    }
    const std::size_t n_terms = factors.size();
    Eigen::MatrixXd terms(static_cast<Eigen::Index>(n_terms), ncart * ncart);
    for (std::size_t k = 0; k < n_terms; ++k)
        terms.row(static_cast<Eigen::Index>(k)) =
            Eigen::Map<const Eigen::RowVectorXd>(factors[k].data(), ncart * ncart);

    auto one_e = one_electron_gradient(calc, shell_pairs, *D, *W_cart);
    if (!one_e)
        return std::unexpected("CASSCF gradient: " + one_e.error());

    // Core-core and core-active pairs are the closed-shell form of (D, D) less
    // that of (D_a, D_a); active-active pairs are the 2-RDM.
    const auto density = [&](std::size_t p, std::size_t q, std::size_t r, std::size_t s)
    {
        const double mean_field = 2.0 * ((*D)(p, q) * (*D)(r, s) - (*Da)(p, q) * (*Da)(r, s)) -
                                  ((*D)(p, r) * (*D)(q, s) - (*Da)(p, r) * (*Da)(q, s));
        const double *bra = terms.data() + (p + q * static_cast<std::size_t>(ncart)) * n_terms;
        const double *ket = terms.data() + (r + s * static_cast<std::size_t>(ncart)) * n_terms;
        double active = 0.0;
        for (std::size_t k = 0; k < n_terms; ++k)
            active += signs[k] * bra[k] * ket[k];
        return mean_field + 2.0 * active;
    };
    auto two_e = two_electron_gradient(calc, shell_pairs, density);
    if (!two_e)
        return std::unexpected("CASSCF gradient: " + two_e.error());

    return one_e->total() + *two_e + compute_nuclear_repulsion_gradient(calc);
}
