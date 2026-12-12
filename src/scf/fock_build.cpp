#include "fock_build.h"

#include "basis/spherical.h"
#include "integrals/base.h"
#include "post_hf/ri/ri_eri.h"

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

std::expected<Eigen::MatrixXd, std::string> HartreeFock::SCF::exchange_matrix(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density)
{
    // build_ri_k takes its dense form for a non-symmetric D; the fused direct
    // loop accumulates K(a,c) += D(b,d)·(ab|cd) over every distinct orbit tuple
    // (fock_accumulate.h), which assumes nothing about D's symmetry, and
    // replicates rather than symmetrizes for a density that does not carry the
    // point group.
    if (calc._scf._ri_jk)
    {
        if (calc._ri_pair_factors.size() == 0)
            return std::unexpected("exchange_matrix: RI-JK cache is not ready.");
        return HartreeFock::Correlation::RI::build_ri_k(calc, density);
    }
    auto D = HartreeFock::BasisFunctions::to_cartesian(calc._shells, density);
    if (!D)
        return std::unexpected(D.error());
    return HartreeFock::BasisFunctions::to_working(
        calc._shells, _compute_2e_k_direct(shell_pairs, *D, calc._shells.nbasis(), calc._integral._engine,
                                           HartreeFock::ERIKernel::Coulomb, 0.0, calc._integral._tol_eri,
                                           integral_ops(calc)));
}

std::expected<std::vector<Eigen::MatrixXd>, std::string> HartreeFock::SCF::fock_batch(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    std::span<const HartreeFock::Integrals::FockChannel> channels)
{
    const std::size_t nw = calc.working_nbasis();
    if (calc._scf._ri_jk)
    {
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
                                    HartreeFock::ERIKernel::Coulomb, 0.0, calc._integral._tol_eri,
                                    integral_ops(calc));
    for (auto &M : G)
    {
        auto W = HartreeFock::BasisFunctions::to_working(calc._shells, M);
        if (!W)
            return std::unexpected(W.error());
        M = std::move(*W);
    }
    return G;
}
