#include "mp2.h"
#include "mp2_internal.h"
#include "post_hf/ri/ri_eri.h"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <expected>
#include <functional>
#include <string>

namespace
{
    using HartreeFock::Correlation::detail::ChemistsERIs;
    using HartreeFock::Correlation::detail::RMP2Dims;
    using HartreeFock::Correlation::detail::idx_ovov;
    using HartreeFock::Correlation::detail::idx_t2;
    using OVOVTileProducer = std::function<std::expected<void, std::string>(
        int, const HartreeFock::Correlation::detail::RMP2OVOVPairTileConsumer &)>;
    constexpr int compact_ovov_tile_width=32;

    std::expected<void, std::string> canonical_kernel(
        const ChemistsERIs &eris,
        int n_occ,
        int n_virt,
        bool with_t2,
        bool compact_t2,
        const OVOVTileProducer *direct_ovov,
        std::vector<double> &t2,
        std::vector<double> &packed_t2,
        double &e_ss,
        double &e_os)
    {
        e_ss = 0.0;
        e_os = 0.0;
        // The compact DH path consumes the ordered OVOV tile interface.  The
        // exchange contribution needs (ib|ja), which may live in another
        // tile.  After the first pass t_ij^ab is already in pair-packed
        // storage, so (ib|ja)=t_ij^ba*Delta_ij^ab can be recovered without
        // retaining or randomly indexing OVOV.
        if (with_t2 && compact_t2)
        {
            const auto producer=[&](int width,
                                    const HartreeFock::Correlation::detail::RMP2OVOVPairTileConsumer &consumer)
                -> std::expected<void,std::string>
            {
                return direct_ovov ? (*direct_ovov)(width,consumer) :
                    HartreeFock::Correlation::detail::for_each_rmp2_ovov_pair_tile(eris,width,consumer);
            };
            auto compact=HartreeFock::Correlation::detail::contract_rmp2_ovov_tiles(
                n_occ,n_virt,eris.mo_energy,compact_ovov_tile_width,producer);
            if (!compact) return std::unexpected(compact.error());
            packed_t2=std::move(compact->t2_pair_packed);
            e_ss=compact->e_corr_ss;
            e_os=compact->e_corr_os;
            return {};
        }
        if (with_t2 && !compact_t2)
            t2.assign(static_cast<std::size_t>(n_occ) * n_occ * n_virt * n_virt, 0.0);

        // Canonical RHF MP2 can be evaluated directly from the transformed ovov
        // integrals. Exploit (ia|jb) = (jb|ia) pair symmetry by iterating over
        // the upper triangle 0 <= i <= j < n_occ, doubling off-diagonal
        // energy contributions and mirroring T2(j, i, b, a) = T2(i, j, a, b).
        const int n_pairs = n_occ * (n_occ + 1) / 2;
        const double b_tri = 2.0 * static_cast<double>(n_occ) + 1.0;
        // Per-pair partials summed in pair order below, so the energy does not
        // depend on the thread count (no OpenMP reduction).
        std::vector<double> pair_e_ss(static_cast<std::size_t>(n_pairs));
        std::vector<double> pair_e_os(static_cast<std::size_t>(n_pairs));
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int ij = 0; ij < n_pairs; ++ij)
        {
            int i = static_cast<int>(std::floor(
                0.5 * (b_tri - std::sqrt(b_tri * b_tri - 8.0 * static_cast<double>(ij)))));
            auto row_start = [n_occ](int r) noexcept -> int
            {
                return r * n_occ - r * (r - 1) / 2;
            };
            while (row_start(i + 1) <= ij)
                ++i;
            while (row_start(i) > ij)
                --i;
            const int j = ij - row_start(i) + i;

            const double sym_factor = (i == j) ? 1.0 : 2.0;
            const double eij = eris.mo_energy(i) + eris.mo_energy(j);
            double pair_ss = 0.0;
            double pair_os = 0.0;
            for (int a = 0; a < n_virt; ++a)
            {
                const double eija = eij - eris.mo_energy(n_occ + a);
                const double *gijab_row = &eris.ovov[idx_ovov(i, a, j, 0, n_occ, n_virt)];
                double *t2_ij_row = (with_t2 && !compact_t2)
                                        ? &t2[idx_t2(i, j, a, 0, n_occ, n_virt)]
                                        : nullptr;
                for (int b = 0; b < n_virt; ++b)
                {
                    const double gijab = gijab_row[b];
                    const double gijba = eris.ovov[idx_ovov(i, b, j, a, n_occ, n_virt)];
                    const double denom = eija - eris.mo_energy(n_occ + b);
                    const double t = gijab / denom;
                    const double edi = 2.0 * t * gijab;
                    const double exi = -t * gijba;
                    pair_ss += 0.5 * edi + exi;
                    pair_os += 0.5 * edi;
                    if (t2_ij_row)
                    {
                        t2_ij_row[b] = t;
                        if (i != j)
                            t2[idx_t2(j, i, b, a, n_occ, n_virt)] = t;
                    }
                }
            }
            pair_e_ss[ij] = sym_factor * pair_ss;
            pair_e_os[ij] = sym_factor * pair_os;
        }
        for (int ij = 0; ij < n_pairs; ++ij)
        {
            e_ss += pair_e_ss[ij];
            e_os += pair_e_os[ij];
        }
        return {};
    }

}

namespace HartreeFock::Correlation
{
    std::expected<RMP2Result, std::string> rmp2_kernel(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const HartreeFock::OptionsMP2 &options)
    {
        auto dims_res = detail::resolve_rmp2_dims(calculator, options);
        if (!dims_res)
            return std::unexpected(dims_res.error());
        const RMP2Dims &dims = *dims_res;

        const bool compact_direct=options.with_t2 && options.compact_t2_storage;
        const bool stream_ri_energy = calculator._mp2.use_ri && !options.with_t2;
        auto eris_res = detail::make_eris_rmp2(calculator, shell_pairs, dims,
                                                !compact_direct && !stream_ri_energy);
        if (!eris_res)
            return std::unexpected(eris_res.error());
        const ChemistsERIs &eris = *eris_res;

        RMP2Result out;
        out.n_occ = dims.n_occ;
        out.n_virt = dims.n_virt;
        out.active_mo = dims.active_mo;
        out.mo_coeff = eris.mo_coeff;
        out.mo_energy = eris.mo_energy;
        out.mo_occ = Eigen::VectorXd::Zero(dims.n_mo);
        out.mo_occ.head(dims.n_occ).setConstant(2.0);

        if (stream_ri_energy)
        {
            // Streaming energy-only RI-MP2 (W3.5): compute only upper-triangle
            // G_ij = B_i * B_j^T (nvirt x nvirt) per (i <= j) pair without
            // materializing the O(o^2 v^2) ovov tensor (2x fewer FLOPs, O(v^2) RAM).
            auto ri_ready = HartreeFock::Correlation::RI::ensure_ri_3c_ready(calculator);
            if (!ri_ready)
                return std::unexpected("rmp2_kernel: " + ri_ready.error());
            if (!calculator._ri_metric_factor)
                return std::unexpected("rmp2_kernel: RI metric factorization is missing.");
            const Eigen::MatrixXd &pair_factors =
                HartreeFock::Correlation::RI::build_ri_pair_factors(calculator);
            const Eigen::MatrixXd C_occ = eris.mo_coeff.leftCols(dims.n_occ);
            const Eigen::MatrixXd C_virt = eris.mo_coeff.middleCols(dims.n_occ, dims.n_virt);
            const Eigen::MatrixXd b_ov =
                HartreeFock::Correlation::RI::build_ri_mo_block(pair_factors, C_occ, C_virt);

            const int no = dims.n_occ, nv = dims.n_virt;
            const int n_pairs = no * (no + 1) / 2;
            std::vector<double> pair_e_ss(static_cast<std::size_t>(n_pairs), 0.0);
            std::vector<double> pair_e_os(static_cast<std::size_t>(n_pairs), 0.0);
            const auto row_start = [no](int i) { return i * no - i * (i - 1) / 2; };

#pragma omp parallel
            {
                Eigen::MatrixXd G(nv, nv);
#pragma omp for schedule(dynamic, 1)
                for (int ij = 0; ij < n_pairs; ++ij)
                {
                    int i = 0;
                    while (row_start(i + 1) <= ij)
                        ++i;
                    const int j = ij - row_start(i) + i;
                    const auto Bi = b_ov.middleRows(static_cast<Eigen::Index>(i) * nv, nv);
                    const auto Bj = b_ov.middleRows(static_cast<Eigen::Index>(j) * nv, nv);
                    G.noalias() = Bi * Bj.transpose();

                    const double sym_factor = (i == j) ? 1.0 : 2.0;
                    const double eij = eris.mo_energy(i) + eris.mo_energy(j);
                    double pair_ss = 0.0, pair_os = 0.0;
                    for (int a = 0; a < nv; ++a)
                    {
                        const double eija = eij - eris.mo_energy(no + a);
                        for (int b = 0; b < nv; ++b)
                        {
                            const double gijab = G(a, b);
                            const double gijba = G(b, a);
                            const double t = gijab / (eija - eris.mo_energy(no + b));
                            const double edi = 2.0 * t * gijab;
                            pair_ss += 0.5 * edi - t * gijba;
                            pair_os += 0.5 * edi;
                        }
                    }
                    pair_e_ss[static_cast<std::size_t>(ij)] = sym_factor * pair_ss;
                    pair_e_os[static_cast<std::size_t>(ij)] = sym_factor * pair_os;
                }
            }
            out.e_corr_ss = 0.0;
            out.e_corr_os = 0.0;
            for (int ij = 0; ij < n_pairs; ++ij)
            {
                out.e_corr_ss += pair_e_ss[static_cast<std::size_t>(ij)];
                out.e_corr_os += pair_e_os[static_cast<std::size_t>(ij)];
            }
            out.e_corr = out.e_corr_ss + out.e_corr_os;
            return out;
        }

        OVOVTileProducer direct_ovov;
        if (compact_direct)
        {
            direct_ovov=[&calculator,&shell_pairs,&eris](
                int width,const detail::RMP2OVOVPairTileConsumer &consumer)
            {
                return detail::for_each_rmp2_direct_ovov_pair_tile(
                    calculator,shell_pairs,eris,width,consumer);
            };
        }
        auto canonical=canonical_kernel(eris,dims.n_occ,dims.n_virt,options.with_t2,
                                        options.compact_t2_storage,
                                        compact_direct ? &direct_ovov : nullptr,
                                        out.t2,out.t2_pair_packed,
                                        out.e_corr_ss,out.e_corr_os);
        if (!canonical) return std::unexpected(canonical.error());
        if (compact_direct)
        {
            auto source=make_rmp2_scratch_t2_source(
                out.n_occ,out.n_virt,out.t2_pair_packed);
            if(!source) return std::unexpected(source.error());
            out.t2_source=std::move(*source);
            std::vector<double>().swap(out.t2_pair_packed);
        }
        out.e_corr = out.e_corr_ss + out.e_corr_os;
        out.converged = true;
        out.n_iter = 0;
        if (!options.with_t2)
            out.t2.clear();
        return out;
    }

    std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
    rmp2_gamma1_intermediates(const RMP2Result &result)
    {
        if (result.t2.empty())
            return std::unexpected("rmp2_gamma1_intermediates: T2 amplitudes not stored.");

        const int nocc = result.n_occ;
        const int nvirt = result.n_virt;
        const std::size_t nv2 = static_cast<std::size_t>(nvirt) * nvirt;
        const std::size_t nocc2 = static_cast<std::size_t>(nocc) * nocc;
        const std::size_t block_i = static_cast<std::size_t>(nocc) * nv2;

        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        // Build theta(i, j, c, b) = 2 * t(i, j, c, b) - t(i, j, b, c) once so both
        // dvv and doo reduce to BLAS3 DGEMMs instead of 5-nested scalar loops.
        std::vector<double> theta(result.t2.size());
        for (std::size_t ij = 0; ij < nocc2; ++ij)
        {
            const double *t_ij = result.t2.data() + ij * nv2;
            double *th_ij = theta.data() + ij * nv2;
            for (int c = 0; c < nvirt; ++c)
                for (int b = 0; b < nvirt; ++b)
                    th_ij[static_cast<std::size_t>(c) * nvirt + b] =
                        2.0 * t_ij[static_cast<std::size_t>(c) * nvirt + b] -
                        t_ij[static_cast<std::size_t>(b) * nvirt + c];
        }

        const Eigen::Map<const RowMat> t_flat(
            result.t2.data(), static_cast<Eigen::Index>(nocc2 * nvirt), nvirt);
        const Eigen::Map<const RowMat> th_flat(
            theta.data(), static_cast<Eigen::Index>(nocc2 * nvirt), nvirt);
        Eigen::MatrixXd dvv = t_flat.transpose() * th_flat;

        Eigen::MatrixXd doo = Eigen::MatrixXd::Zero(nocc, nocc);
        for (int i = 0; i < nocc; ++i)
        {
            const Eigen::Map<const RowMat> t_i(
                result.t2.data() + static_cast<std::size_t>(i) * block_i, nocc, static_cast<Eigen::Index>(nv2));
            const Eigen::Map<const RowMat> th_i(
                theta.data() + static_cast<std::size_t>(i) * block_i, nocc, static_cast<Eigen::Index>(nv2));
            doo.noalias() += t_i * th_i.transpose();
        }

        return std::make_pair(-doo, dvv);
    }

    std::expected<Eigen::MatrixXd, std::string>
    rmp2_make_rdm1(const RMP2Result &result, bool ao_repr)
    {
        auto gamma = rmp2_gamma1_intermediates(result);
        if (!gamma)
            return std::unexpected(gamma.error());
        const auto &[doo, dvv] = *gamma;

        const int nmo = result.n_occ + result.n_virt;
        Eigen::MatrixXd dm1 = Eigen::MatrixXd::Zero(nmo, nmo);
        // Closed-shell MP2 starts from a doubly occupied RHF reference, then
        // adds the correlated occupied/virtual corrections symmetrically.
        dm1.topLeftCorner(result.n_occ, result.n_occ) =
            2.0 * Eigen::MatrixXd::Identity(result.n_occ, result.n_occ) + doo + doo.transpose();
        dm1.bottomRightCorner(result.n_virt, result.n_virt) = dvv + dvv.transpose();

        if (ao_repr)
            return Eigen::MatrixXd(result.mo_coeff * dm1 * result.mo_coeff.transpose());
        return dm1;
    }

    std::expected<std::vector<double>, std::string>
    rmp2_make_rdm2(const RMP2Result &result, bool ao_repr)
    {
        if (result.t2.empty())
            return std::unexpected("rmp2_make_rdm2: T2 amplitudes not stored.");

        const int nocc = result.n_occ;
        const int nvirt = result.n_virt;
        const int nmo = nocc + nvirt;
        const std::size_t N = static_cast<std::size_t>(nmo);
        auto idx2 = [N](int p, int q, int r, int s) -> std::size_t
        {
            return ((static_cast<std::size_t>(p) * N + q) * N + r) * N + s;
        };

        std::vector<double> dm2(N * N * N * N, 0.0);
        // The explicit ovov block carries the genuine MP2 pair-correlation
        // contribution; the later loops fold in the disconnected reference and
        // one-particle-density terms to form a full spin-summed 2-RDM.
        for (int i = 0; i < nocc; ++i)
            for (int a = 0; a < nvirt; ++a)
                for (int j = 0; j < nocc; ++j)
                    for (int b = 0; b < nvirt; ++b)
                    {
                        const double tab = result.t2[idx_t2(i, j, a, b, nocc, nvirt)];
                        const double tba = result.t2[idx_t2(i, j, b, a, nocc, nvirt)];
                        const double dovov = 2.0 * (2.0 * tab - tba);
                        dm2[idx2(i, nocc + a, j, nocc + b)] = dovov;
                        dm2[idx2(nocc + a, i, nocc + b, j)] = dovov;
                    }

        auto rdm1_res = rmp2_make_rdm1(result, false);
        if (!rdm1_res)
            return std::unexpected(rdm1_res.error());
        Eigen::MatrixXd dm1 = *rdm1_res;
        for (int i = 0; i < nocc; ++i)
            dm1(i, i) -= 2.0;

        for (int i = 0; i < nocc; ++i)
            for (int p = 0; p < nmo; ++p)
                for (int q = 0; q < nmo; ++q)
                {
                    dm2[idx2(i, i, p, q)] += 2.0 * dm1(q, p);
                    dm2[idx2(p, q, i, i)] += 2.0 * dm1(q, p);
                    dm2[idx2(p, i, i, q)] -= dm1(q, p);
                    dm2[idx2(i, p, q, i)] -= dm1(p, q);
                }

        for (int i = 0; i < nocc; ++i)
            for (int j = 0; j < nocc; ++j)
            {
                dm2[idx2(i, i, j, j)] += 4.0;
                dm2[idx2(i, j, j, i)] -= 2.0;
            }

        if (!ao_repr)
            return dm2;

        const std::size_t nao = static_cast<std::size_t>(result.mo_coeff.rows());
        const std::size_t nmo_s = static_cast<std::size_t>(nmo);
        const std::size_t nmo2 = nmo_s * nmo_s;
        const std::size_t nmo3 = nmo2 * nmo_s;
        const std::size_t nao2 = nao * nao;
        const std::size_t nao3 = nao2 * nao;
        const Eigen::MatrixXd &C = result.mo_coeff;

        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        // Quarter 1: T1[mu, q*r*s] = sum_p C(mu, p) * dm2[p, q*r*s]
        std::vector<double> T1(nao * nmo3);
        {
            const Eigen::Map<const RowMat> dm2_mat(dm2.data(), nmo, static_cast<Eigen::Index>(nmo3));
            Eigen::Map<RowMat> T1_mat(T1.data(), static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nmo3));
            T1_mat.noalias() = C * dm2_mat;
        }

        // Quarter 2: for each mu, T2[mu][nu, r*s] = sum_q C(nu, q) * T1[mu][q, r*s]
        std::vector<double> T2(nao2 * nmo2);
        for (std::size_t mu = 0; mu < nao; ++mu)
        {
            const Eigen::Map<const RowMat> T1_mu(
                T1.data() + mu * nmo3, nmo, static_cast<Eigen::Index>(nmo2));
            Eigen::Map<RowMat> T2_mu(
                T2.data() + mu * nao * nmo2, static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nmo2));
            T2_mu.noalias() = C * T1_mu;
        }

        // Quarter 3: for each (mu, nu), T3[mu,nu][la, s] = sum_r C(la, r) * T2[mu,nu][r, s]
        std::vector<double> T3(nao3 * nmo_s);
        for (std::size_t munu = 0; munu < nao2; ++munu)
        {
            const Eigen::Map<const RowMat> T2_mn(
                T2.data() + munu * nmo2, nmo, nmo);
            Eigen::Map<RowMat> T3_mn(
                T3.data() + munu * nao * nmo_s, static_cast<Eigen::Index>(nao), nmo);
            T3_mn.noalias() = C * T2_mn;
        }

        // Quarter 4: ao[mu*nu*la, si] = sum_s T3[mu*nu*la, s] * C(si, s)
        std::vector<double> ao(nao3 * nao);
        {
            const Eigen::Map<const RowMat> T3_mat(
                T3.data(), static_cast<Eigen::Index>(nao3), nmo);
            Eigen::Map<RowMat> ao_mat(
                ao.data(), static_cast<Eigen::Index>(nao3), static_cast<Eigen::Index>(nao));
            ao_mat.noalias() = T3_mat * C.transpose();
        }
        return ao;
    }
} // namespace HartreeFock::Correlation
