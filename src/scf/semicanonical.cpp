#include "semicanonical.h"

namespace
{
    // Diagonalize F within the occupied and the virtual block of C separately.
    std::expected<HartreeFock::SCF::SemicanonicalSpin, std::string> semicanonicalize_spin(
        const Eigen::MatrixXd &C, const Eigen::MatrixXd &F, int nocc)
    {
        const int nmo = static_cast<int>(C.cols());
        const int nvir = nmo - nocc;
        HartreeFock::SCF::SemicanonicalSpin out;
        out.nocc = nocc;
        out.mo_coefficients.resize(C.rows(), nmo);

        // An empty block (e.g. no beta electrons) is skipped, not diagonalized.
        auto rotate = [&](int first, int count) -> std::expected<void, std::string>
        {
            if (count == 0)
                return {};
            const Eigen::MatrixXd block = C.middleCols(first, count);
            const Eigen::MatrixXd f = block.transpose() * F * block;
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(0.5 * (f + f.transpose()));
            if (eig.info() != Eigen::Success)
                return std::unexpected("semicanonicalize_rohf: block diagonalization failed.");
            out.mo_coefficients.middleCols(first, count) = block * eig.eigenvectors();
            return {};
        };
        if (auto r = rotate(0, nocc); !r)
            return std::unexpected(r.error());
        if (auto r = rotate(nocc, nvir); !r)
            return std::unexpected(r.error());

        const Eigen::MatrixXd f_mo = out.mo_coefficients.transpose() * F * out.mo_coefficients;
        out.mo_energies = f_mo.diagonal();
        out.f_ov = f_mo.topRightCorner(nocc, nvir);
        return out;
    }
} // namespace

std::expected<HartreeFock::SCF::SemicanonicalROHF, std::string>
HartreeFock::SCF::semicanonicalize_rohf(
    const Eigen::MatrixXd &C,
    const Eigen::MatrixXd &F_alpha,
    const Eigen::MatrixXd &F_beta,
    int n_alpha,
    int n_beta)
{
    const Eigen::Index nb = C.rows();
    if (F_alpha.rows() != nb || F_alpha.cols() != nb || F_beta.rows() != nb || F_beta.cols() != nb)
        return std::unexpected("semicanonicalize_rohf: Fock matrices do not match the MO coefficient rows.");
    if (n_beta < 0 || n_alpha < n_beta || n_alpha > C.cols())
        return std::unexpected("semicanonicalize_rohf: need 0 <= n_beta <= n_alpha <= nmo.");

    auto alpha = semicanonicalize_spin(C, F_alpha, n_alpha);
    if (!alpha)
        return std::unexpected(alpha.error());
    auto beta = semicanonicalize_spin(C, F_beta, n_beta);
    if (!beta)
        return std::unexpected(beta.error());
    return SemicanonicalROHF{std::move(*alpha), std::move(*beta)};
}
