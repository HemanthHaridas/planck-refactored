#include "fock_build.h"

#include "basis/spherical.h"
#include "integrals/base.h"
#include "post_hf/ri/ri_eri.h"

namespace
{
    bool has_valid_stored_eri(const HartreeFock::Calculator &calc, std::size_t nw)
    {
        if (calc._scf._ri_jk || calc._eri.empty())
            return false;
        const std::size_t nw2 = nw * nw;
        if (nw == 0 || calc._eri.size() != nw2 * nw2)
            return false;
        return calc._eri_key == calc.eri_cache_key();
    }

    // Exact stored-ERI contraction for arbitrary FockChannel batches (symmetric
    // or antisymmetric Pk, working basis). Sequential unit-stride reads of
    // calc._eri, OpenMP parallel over bra index mu (disjoint outputs -> bitwise
    // thread-count invariant).
    std::vector<Eigen::MatrixXd> contract_stored_eri_batch(
        const std::vector<double> &eri,
        std::size_t nw,
        std::span<const HartreeFock::Integrals::FockChannel> channels)
    {
        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        const Eigen::Index n = static_cast<Eigen::Index>(nw);
        const Eigen::Index n2 = n * n;
        const std::size_t nch = channels.size();
        std::vector<Eigen::MatrixXd> out(nch, Eigen::MatrixXd::Zero(n, n));
        if (nch == 0 || nw == 0)
            return out;

        // Collect J channels and K channels.
        std::vector<std::size_t> j_idx, k_idx;
        for (std::size_t c = 0; c < nch; ++c)
        {
            if (channels[c].Pj && channels[c].cj != 0.0)
                j_idx.push_back(c);
            if (channels[c].Pk && channels[c].ck != 0.0)
                k_idx.push_back(c);
        }

        // Coulomb: J_c(mu, nu) = sum_{lam, sig} ERI[(mu,nu),(lam,sig)] * Pj_c(lam, sig).
        if (!j_idx.empty())
        {
            const Eigen::Index nj = static_cast<Eigen::Index>(j_idx.size());
            Eigen::MatrixXd Pj_flat(n2, nj);
            for (Eigen::Index col = 0; col < nj; ++col)
            {
                const Eigen::MatrixXd &P = *channels[j_idx[static_cast<std::size_t>(col)]].Pj;
                const double cj = channels[j_idx[static_cast<std::size_t>(col)]].cj;
                for (Eigen::Index lam = 0; lam < n; ++lam)
                    for (Eigen::Index sig = 0; sig < n; ++sig)
                        Pj_flat(lam * n + sig, col) = cj * P(lam, sig);
            }
            const Eigen::Map<const RowMat> eri_mat(eri.data(), n2, n2);
            Eigen::MatrixXd J_flat(n2, nj);
            constexpr Eigen::Index kRowBlock = 64;
#pragma omp parallel for schedule(static)
            for (Eigen::Index r0 = 0; r0 < n2; r0 += kRowBlock)
            {
                const Eigen::Index len = std::min(kRowBlock, n2 - r0);
                J_flat.middleRows(r0, len).noalias() = eri_mat.middleRows(r0, len) * Pj_flat;
            }
            for (Eigen::Index col = 0; col < nj; ++col)
            {
                Eigen::MatrixXd &G = out[j_idx[static_cast<std::size_t>(col)]];
                for (Eigen::Index mu = 0; mu < n; ++mu)
                    for (Eigen::Index nu = 0; nu < n; ++nu)
                        G(mu, nu) += J_flat(mu * n + nu, col);
            }
        }

        // Exchange: K_c(mu, lam) = sum_{nu, sig} ERI[(mu,nu),(lam,sig)] * Pk_c(nu, sig).
        // Group Pk_c(nu, :) across all K channels into per-nu slabs (n x nk) so
        // each (mu, nu) block is a unit-stride GEMM E_{mu,nu} * Pk_slab[nu].
        if (!k_idx.empty())
        {
            const Eigen::Index nk = static_cast<Eigen::Index>(k_idx.size());
            std::vector<Eigen::MatrixXd> pk_slabs(nw, Eigen::MatrixXd(n, nk));
            for (Eigen::Index col = 0; col < nk; ++col)
            {
                const Eigen::MatrixXd &P = *channels[k_idx[static_cast<std::size_t>(col)]].Pk;
                const double ck = channels[k_idx[static_cast<std::size_t>(col)]].ck;
                for (std::size_t nu = 0; nu < nw; ++nu)
                    pk_slabs[nu].col(col) = ck * P.row(static_cast<Eigen::Index>(nu)).transpose();
            }

#pragma omp parallel
            {
                Eigen::MatrixXd K_mu(n, nk);
#pragma omp for schedule(static)
                for (Eigen::Index mu = 0; mu < n; ++mu)
                {
                    K_mu.setZero();
                    for (std::size_t nu = 0; nu < nw; ++nu)
                    {
                        const double *blk = eri.data() + (static_cast<std::size_t>(mu) * nw + nu) * static_cast<std::size_t>(n2);
                        const Eigen::Map<const RowMat> E_mn(blk, n, n);
                        K_mu.noalias() += E_mn * pk_slabs[nu];
                    }
                    for (Eigen::Index col = 0; col < nk; ++col)
                        out[k_idx[static_cast<std::size_t>(col)]].row(mu) += K_mu.col(col).transpose();
                }
            }
        }
        return out;
    }
} // namespace

std::expected<Eigen::MatrixXd, std::string> HartreeFock::SCF::two_electron_fock(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density)
{
    // The SCF's own operator: fitted when the SCF ran RI-JK
    // (docs/SCF_ORBITAL_HESSIAN_OPERATOR.md). The RI builders work in
    // the working basis, so no lift.
    if (calc._scf._ri_jk)
    {
        if (calc._ri_pair_factors.size() == 0)
            return std::unexpected("two_electron_fock: RI-JK cache is not ready.");
        return HartreeFock::Correlation::RI::build_ri_fock_rhf(calc, density);
    }
    const std::size_t nw = calc.working_nbasis();
    if (has_valid_stored_eri(calc, nw))
    {
        const HartreeFock::Integrals::FockChannel ch = {&density, 1.0, &density, -0.5};
        return contract_stored_eri_batch(calc._eri, nw, std::span<const HartreeFock::Integrals::FockChannel>(&ch, 1)).front();
    }
    auto D = HartreeFock::BasisFunctions::to_cartesian(calc._shells, density);
    if (!D)
        return std::unexpected(D.error());
    return HartreeFock::BasisFunctions::to_working(
        calc._shells, _compute_2e_fock(shell_pairs, *D, calc._shells.nbasis(), calc._integral._engine,
                                       HartreeFock::ERIKernel::Coulomb, 0.0, calc._integral._tol_eri,
                                       integral_ops(calc)));
}

std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string> HartreeFock::SCF::two_electron_fock_uhf(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density_alpha,
    const Eigen::MatrixXd &density_beta)
{
    if (calc._scf._ri_jk) // as two_electron_fock
    {
        if (calc._ri_pair_factors.size() == 0)
            return std::unexpected("two_electron_fock_uhf: RI-JK cache is not ready.");
        return HartreeFock::Correlation::RI::build_ri_fock_uhf(calc, density_alpha, density_beta);
    }
    const std::size_t nw = calc.working_nbasis();
    if (has_valid_stored_eri(calc, nw))
    {
        const Eigen::MatrixXd total = density_alpha + density_beta;
        const HartreeFock::Integrals::FockChannel ch[2] = {
            {&total, 1.0, &density_alpha, -1.0},
            {&total, 1.0, &density_beta, -1.0},
        };
        auto res = contract_stored_eri_batch(calc._eri, nw, std::span<const HartreeFock::Integrals::FockChannel>(ch, 2));
        return std::pair{std::move(res[0]), std::move(res[1])};
    }
    auto Da = HartreeFock::BasisFunctions::to_cartesian(calc._shells, density_alpha);
    auto Db = HartreeFock::BasisFunctions::to_cartesian(calc._shells, density_beta);
    if (!Da || !Db)
        return std::unexpected(!Da ? Da.error() : Db.error());
    auto [fa, fb] = _compute_2e_fock_uhf(shell_pairs, *Da, *Db, calc._shells.nbasis(), calc._integral._engine,
                                         HartreeFock::ERIKernel::Coulomb, 0.0, calc._integral._tol_eri,
                                         integral_ops(calc));
    auto Ga = HartreeFock::BasisFunctions::to_working(calc._shells, fa);
    auto Gb = HartreeFock::BasisFunctions::to_working(calc._shells, fb);
    if (!Ga || !Gb)
        return std::unexpected(!Ga ? Ga.error() : Gb.error());
    return std::pair{std::move(*Ga), std::move(*Gb)};
}

std::expected<std::vector<Eigen::MatrixXd>, std::string> HartreeFock::SCF::fock_batch(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    std::span<const HartreeFock::Integrals::FockChannel> channels,
    HartreeFock::ERIKernel kernel, double omega)
{
    const std::size_t nw = calc.working_nbasis();
    if (calc._scf._ri_jk)
    {
        if (kernel != HartreeFock::ERIKernel::Coulomb)
            return std::unexpected("fock_batch: RI-JK has no attenuated batch build.");
        // ponytail: one fitted J and K per channel; no shared pass. The fitted
        // build is already cheap; batch it if a profile says so.
        if (calc._ri_pair_factors.size() == 0)
            return std::unexpected("fock_batch: RI-JK cache is not ready.");
        std::vector<Eigen::MatrixXd> unpacked;
        for (const auto &c : channels)
            if (c.Pk && unpacked.empty())
                unpacked = HartreeFock::Correlation::RI::build_ri_3index_unpacked(calc);
        std::vector<Eigen::MatrixXd> out;
        out.reserve(channels.size());
        for (const auto &c : channels)
        {
            Eigen::MatrixXd G = Eigen::MatrixXd::Zero(nw, nw);
            if (c.Pj)
                G += c.cj * HartreeFock::Correlation::RI::build_ri_j(calc, *c.Pj);
            if (c.Pk)
                G += c.ck * HartreeFock::Correlation::RI::build_ri_k(calc, *c.Pk, &unpacked);
            out.push_back(std::move(G));
        }
        return out;
    }
    if (kernel == HartreeFock::ERIKernel::Coulomb && has_valid_stored_eri(calc, nw))
        return contract_stored_eri_batch(calc._eri, nw, channels);
    // Lift each distinct density once (to_cartesian is the identity in
    // Cartesian mode), keyed by address: channels often share one.
    std::vector<std::pair<const Eigen::MatrixXd *, Eigen::MatrixXd>> lifted;
    const auto lift = [&](const Eigen::MatrixXd *D) -> std::expected<const Eigen::MatrixXd *, std::string>
    {
        if (!D)
            return nullptr;
        for (const auto &[key, M] : lifted)
            if (key == D)
                return &M;
        auto L = HartreeFock::BasisFunctions::to_cartesian(calc._shells, *D);
        if (!L)
            return std::unexpected(L.error());
        lifted.emplace_back(D, std::move(*L));
        return &lifted.back().second;
    };
    lifted.reserve(2 * channels.size()); // stable addresses
    std::vector<HartreeFock::Integrals::FockChannel> cart(channels.begin(), channels.end());
    for (auto &c : cart)
    {
        auto Pj = lift(c.Pj);
        auto Pk = lift(c.Pk);
        if (!Pj || !Pk)
            return std::unexpected(!Pj ? Pj.error() : Pk.error());
        c.Pj = *Pj;
        c.Pk = *Pk;
    }
    auto G = _compute_2e_fock_batch(shell_pairs, cart, calc._shells.nbasis(), calc._integral._engine,
                                    kernel, omega, calc._integral._tol_eri, integral_ops(calc));
    for (auto &M : G)
    {
        auto W = HartreeFock::BasisFunctions::to_working(calc._shells, M);
        if (!W)
            return std::unexpected(W.error());
        M = std::move(*W);
    }
    return G;
}
