#include "mp2.h"
#include "mp2_internal.h"
#include "scf/semicanonical.h"

#include <cmath>
#include <expected>
#include <string>

namespace
{
    using HartreeFock::Correlation::detail::UChemistsERIs;
    using HartreeFock::Correlation::detail::UMP2Dims;
    using HartreeFock::Correlation::detail::idx_ovOV;
    using HartreeFock::Correlation::detail::idx_ovov;
    using HartreeFock::Correlation::detail::idx_t2;
    using HartreeFock::Correlation::detail::idx_t2_ab;

    double ump2_same_spin_channel(
        const std::vector<double> &ovov,
        const Eigen::VectorXd &eps,
        int nocc,
        int nvir,
        bool with_t2,
        std::vector<double> &t2)
    {
        double e_ss = 0.0;
        const int n_pairs = nocc * (nocc + 1) / 2;
        const double b_tri = 2.0 * static_cast<double>(nocc) + 1.0;
        // Per-pair partials summed in pair order below (thread-count invariant).
        std::vector<double> pair_e(static_cast<std::size_t>(n_pairs));
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int ij = 0; ij < n_pairs; ++ij)
        {
            int i = static_cast<int>(std::floor(
                0.5 * (b_tri - std::sqrt(b_tri * b_tri - 8.0 * static_cast<double>(ij)))));
            auto row_start = [nocc](int r) noexcept -> int
            {
                return r * nocc - r * (r - 1) / 2;
            };
            while (row_start(i + 1) <= ij)
                ++i;
            while (row_start(i) > ij)
                --i;
            const int j = ij - row_start(i) + i;

            const double sym_factor = (i == j) ? 1.0 : 2.0;
            const double eij = eps(i) + eps(j);
            double pair_ss = 0.0;
            for (int a = 0; a < nvir; ++a)
            {
                const double eija = eij - eps(nocc + a);
                const double *gab_row = &ovov[idx_ovov(i, a, j, 0, nocc, nvir)];
                double *t2_row = with_t2 ? &t2[idx_t2(i, j, a, 0, nocc, nvir)] : nullptr;
                for (int b = 0; b < nvir; ++b)
                {
                    const double gab = gab_row[b];
                    const double gba = ovov[idx_ovov(i, b, j, a, nocc, nvir)];
                    const double denom = eija - eps(nocc + b);
                    const double t = gab / denom;
                    pair_ss += 0.5 * t * (gab - gba);
                    if (t2_row)
                    {
                        const double t_anti = (gab - gba) / denom;
                        t2_row[b] = t_anti;
                        if (i != j)
                            t2[idx_t2(j, i, b, a, nocc, nvir)] = t_anti;
                    }
                }
            }
            pair_e[ij] = sym_factor * pair_ss;
        }
        for (const double e : pair_e)
            e_ss += e;
        return e_ss;
    }

    void canonical_kernel(
        const UChemistsERIs &eris,
        const UMP2Dims &dims,
        bool with_t2,
        std::vector<double> &t2aa,
        std::vector<double> &t2ab,
        std::vector<double> &t2bb,
        double &e_ss,
        double &e_os)
    {
        const int nocca = dims.nocca, noccb = dims.noccb;
        const int nvira = dims.nvira, nvirb = dims.nvirb;

        if (with_t2)
        {
            t2aa.assign(static_cast<std::size_t>(nocca) * nocca * nvira * nvira, 0.0);
            t2ab.assign(static_cast<std::size_t>(nocca) * noccb * nvira * nvirb, 0.0);
            t2bb.assign(static_cast<std::size_t>(noccb) * noccb * nvirb * nvirb, 0.0);
        }

        const Eigen::VectorXd &epsa = eris.mo_energy_a;
        const Eigen::VectorXd &epsb = eris.mo_energy_b;
        e_ss = ump2_same_spin_channel(eris.ovov, epsa, nocca, nvira, with_t2, t2aa) +
               ump2_same_spin_channel(eris.OVOV, epsb, noccb, nvirb, with_t2, t2bb);

        e_os = 0.0;
        // One partial per (i, j), summed in pair order below (thread-count invariant).
        std::vector<double> pair_os(static_cast<std::size_t>(nocca) * noccb, 0.0);
#ifdef USE_OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int i = 0; i < nocca; ++i)
            for (int j = 0; j < noccb; ++j)
            {
                const double eij = epsa(i) + epsb(j);
                double &e_ij = pair_os[static_cast<std::size_t>(i) * noccb + j];
                for (int a = 0; a < nvira; ++a)
                {
                    const double eija = eij - epsa(nocca + a);
                    const double *g_row = &eris.ovOV[idx_ovOV(i, a, j, 0, nocca, noccb, nvira, nvirb)];
                    double *t2_row = with_t2 ? &t2ab[idx_t2_ab(i, j, a, 0, nocca, noccb, nvira, nvirb)] : nullptr;
                    for (int b = 0; b < nvirb; ++b)
                    {
                        const double g = g_row[b];
                        const double denom = eija - epsb(noccb + b);
                        const double t = g / denom;
                        e_ij += t * g;
                        if (t2_row)
                            t2_row[b] = t;
                    }
                }
            }
        for (const double e : pair_os)
            e_os += e;
    }
}

namespace
{
    // The UMP2 doubles on a given orbital set: canonical UHF orbitals, or the
    // semicanonical ROHF ones (whose f_oo, f_vv are diagonal, so the same
    // diagonal-denominator kernel is exact for the doubles).
    std::expected<HartreeFock::Correlation::UMP2Result, std::string> ump2_doubles(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const HartreeFock::OptionsMP2 &options,
        const UMP2Dims &dims,
        const Eigen::MatrixXd &Ca, const Eigen::MatrixXd &Cb,
        const Eigen::VectorXd &epsa, const Eigen::VectorXd &epsb)
    {
        using namespace HartreeFock::Correlation;
        auto eris_res = detail::make_eris_ump2(calculator, shell_pairs, dims, Ca, Cb, epsa, epsb);
        if (!eris_res)
            return std::unexpected(eris_res.error());
        const UChemistsERIs &eris = *eris_res;

        UMP2Result out;
        out.nocca = dims.nocca;
        out.noccb = dims.noccb;
        out.nvira = dims.nvira;
        out.nvirb = dims.nvirb;
        out.active_mo_alpha = dims.active_a;
        out.active_mo_beta = dims.active_b;
        out.mo_coeff_alpha = eris.mo_coeff_a;
        out.mo_coeff_beta = eris.mo_coeff_b;
        out.mo_energy_alpha = eris.mo_energy_a;
        out.mo_energy_beta = eris.mo_energy_b;
        out.mo_occ_alpha = Eigen::VectorXd::Zero(dims.nmoa);
        out.mo_occ_beta = Eigen::VectorXd::Zero(dims.nmob);
        out.mo_occ_alpha.head(dims.nocca).setOnes();
        out.mo_occ_beta.head(dims.noccb).setOnes();

        canonical_kernel(eris, dims, options.with_t2,
                         out.t2_aa, out.t2_ab, out.t2_bb,
                         out.e_corr_ss, out.e_corr_os);
        out.e_corr = out.e_corr_ss + out.e_corr_os;
        out.converged = true;
        out.n_iter = 0;
        if (!options.with_t2)
        {
            out.t2_aa.clear();
            out.t2_ab.clear();
            out.t2_bb.clear();
        }
        return out;
    }

    // Second-order singles of the semicanonical ROHF reference,
    // sum_ia f_ia^2 / (e_i - e_a), over one spin's active occupied and virtual
    // orbitals (PySCF mp/romp2.py e_singles).
    double rohf_singles(const HartreeFock::SCF::SemicanonicalSpin &spin,
                        const std::vector<int> &active, int nocc_full)
    {
        double e = 0.0;
        for (int i : active)
        {
            if (i >= nocc_full)
                continue;
            for (int a : active)
                if (a >= nocc_full)
                    e += spin.f_ov(i, a - nocc_full) * spin.f_ov(i, a - nocc_full) /
                         (spin.mo_energies(i) - spin.mo_energies(a));
        }
        return e;
    }
} // namespace

namespace HartreeFock::Correlation
{
    std::expected<UMP2Result, std::string> ump2_kernel(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const HartreeFock::OptionsMP2 &options)
    {
        // ROHF orbitals are not canonical for either spin Fock; the diagonal
        // denominators below would be wrong for them.
        if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
            return std::unexpected("ump2_kernel: ROHF references go through romp2_kernel.");
        auto dims_res = detail::resolve_ump2_dims(calculator, options);
        if (!dims_res)
            return std::unexpected(dims_res.error());
        const auto &scf = calculator._info._scf;
        return ump2_doubles(calculator, shell_pairs, options, *dims_res,
                            scf.alpha.mo_coefficients, scf.beta.mo_coefficients,
                            scf.alpha.mo_energies, scf.beta.mo_energies);
    }

    std::expected<UMP2Result, std::string> romp2_kernel(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const HartreeFock::OptionsMP2 &options)
    {
        if (calculator._scf._scf != HartreeFock::SCFType::ROHF)
            return std::unexpected("romp2_kernel: ROHF reference required.");
        auto dims_res = detail::resolve_ump2_dims(calculator, options);
        if (!dims_res)
            return std::unexpected(dims_res.error());
        const UMP2Dims &dims = *dims_res;

        const auto &scf = calculator._info._scf;
        auto semi = HartreeFock::SCF::semicanonicalize_rohf(
            scf.alpha.mo_coefficients, scf.alpha.fock, scf.beta.fock,
            dims.nocca_full, dims.noccb_full);
        if (!semi)
            return std::unexpected(semi.error());

        auto out = ump2_doubles(calculator, shell_pairs, options, dims,
                                semi->alpha.mo_coefficients, semi->beta.mo_coefficients,
                                semi->alpha.mo_energies, semi->beta.mo_energies);
        if (!out)
            return out;
        out->e_corr_singles = rohf_singles(semi->alpha, dims.active_a, dims.nocca_full) +
                              rohf_singles(semi->beta, dims.active_b, dims.noccb_full);
        out->e_corr += out->e_corr_singles;
        return out;
    }

    std::expected<
        std::pair<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>,
                  std::pair<Eigen::MatrixXd, Eigen::MatrixXd>>,
        std::string>
    ump2_gamma1_intermediates(const UMP2Result &result)
    {
        if (result.t2_aa.empty() || result.t2_ab.empty() || result.t2_bb.empty())
            return std::unexpected("ump2_gamma1_intermediates: T2 amplitudes not stored.");

        Eigen::MatrixXd dooa = Eigen::MatrixXd::Zero(result.nocca, result.nocca);
        Eigen::MatrixXd doob = Eigen::MatrixXd::Zero(result.noccb, result.noccb);
        Eigen::MatrixXd dvva = Eigen::MatrixXd::Zero(result.nvira, result.nvira);
        Eigen::MatrixXd dvvb = Eigen::MatrixXd::Zero(result.nvirb, result.nvirb);

        // Build the occupied and virtual one-particle-density corrections for
        // each spin block separately, then combine them into alpha/beta 1-RDMs.
        for (int i = 0; i < result.nocca; ++i)
            for (int j = 0; j < result.nocca; ++j)
                for (int m = 0; m < result.nocca; ++m)
                    for (int e = 0; e < result.nvira; ++e)
                        for (int f = 0; f < result.nvira; ++f)
                        {
                            dooa(i, j) -= 0.5 *
                                result.t2_aa[idx_t2(i, m, e, f, result.nocca, result.nvira)] *
                                result.t2_aa[idx_t2(j, m, e, f, result.nocca, result.nvira)];
                        }
        for (int i = 0; i < result.nocca; ++i)
            for (int j = 0; j < result.nocca; ++j)
                for (int m = 0; m < result.noccb; ++m)
                    for (int e = 0; e < result.nvira; ++e)
                        for (int f = 0; f < result.nvirb; ++f)
                            dooa(i, j) -=
                                result.t2_ab[idx_t2_ab(i, m, e, f, result.nocca, result.noccb, result.nvira, result.nvirb)] *
                                result.t2_ab[idx_t2_ab(j, m, e, f, result.nocca, result.noccb, result.nvira, result.nvirb)];

        for (int i = 0; i < result.noccb; ++i)
            for (int j = 0; j < result.noccb; ++j)
                for (int m = 0; m < result.noccb; ++m)
                    for (int e = 0; e < result.nvirb; ++e)
                        for (int f = 0; f < result.nvirb; ++f)
                            doob(i, j) -= 0.5 *
                                result.t2_bb[idx_t2(i, m, e, f, result.noccb, result.nvirb)] *
                                result.t2_bb[idx_t2(j, m, e, f, result.noccb, result.nvirb)];
        for (int i = 0; i < result.noccb; ++i)
            for (int j = 0; j < result.noccb; ++j)
                for (int m = 0; m < result.nocca; ++m)
                    for (int e = 0; e < result.nvira; ++e)
                        for (int f = 0; f < result.nvirb; ++f)
                            doob(i, j) -=
                                result.t2_ab[idx_t2_ab(m, i, e, f, result.nocca, result.noccb, result.nvira, result.nvirb)] *
                                result.t2_ab[idx_t2_ab(m, j, e, f, result.nocca, result.noccb, result.nvira, result.nvirb)];

        for (int b = 0; b < result.nvira; ++b)
            for (int a = 0; a < result.nvira; ++a)
                for (int m = 0; m < result.nocca; ++m)
                    for (int n = 0; n < result.nocca; ++n)
                        for (int e = 0; e < result.nvira; ++e)
                            dvva(b, a) += 0.5 *
                                result.t2_aa[idx_t2(m, n, a, e, result.nocca, result.nvira)] *
                                result.t2_aa[idx_t2(m, n, b, e, result.nocca, result.nvira)];
        for (int b = 0; b < result.nvira; ++b)
            for (int a = 0; a < result.nvira; ++a)
                for (int m = 0; m < result.nocca; ++m)
                    for (int n = 0; n < result.noccb; ++n)
                        for (int e = 0; e < result.nvirb; ++e)
                            dvva(b, a) +=
                                result.t2_ab[idx_t2_ab(m, n, a, e, result.nocca, result.noccb, result.nvira, result.nvirb)] *
                                result.t2_ab[idx_t2_ab(m, n, b, e, result.nocca, result.noccb, result.nvira, result.nvirb)];

        for (int b = 0; b < result.nvirb; ++b)
            for (int a = 0; a < result.nvirb; ++a)
                for (int m = 0; m < result.noccb; ++m)
                    for (int n = 0; n < result.noccb; ++n)
                        for (int e = 0; e < result.nvirb; ++e)
                            dvvb(b, a) += 0.5 *
                                result.t2_bb[idx_t2(m, n, a, e, result.noccb, result.nvirb)] *
                                result.t2_bb[idx_t2(m, n, b, e, result.noccb, result.nvirb)];
        for (int b = 0; b < result.nvirb; ++b)
            for (int a = 0; a < result.nvirb; ++a)
                for (int m = 0; m < result.nocca; ++m)
                    for (int n = 0; n < result.noccb; ++n)
                        for (int e = 0; e < result.nvira; ++e)
                            dvvb(b, a) +=
                                result.t2_ab[idx_t2_ab(m, n, e, a, result.nocca, result.noccb, result.nvira, result.nvirb)] *
                                result.t2_ab[idx_t2_ab(m, n, e, b, result.nocca, result.noccb, result.nvira, result.nvirb)];

        return std::make_pair(std::make_pair(dooa, doob), std::make_pair(dvva, dvvb));
    }

    std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
    ump2_make_rdm1(const UMP2Result &result, bool ao_repr)
    {
        auto gamma = ump2_gamma1_intermediates(result);
        if (!gamma)
            return std::unexpected(gamma.error());
        const auto &[doo, dvv] = *gamma;
        const auto &[dooa, doob] = doo;
        const auto &[dvva, dvvb] = dvv;

        const int nmoa = result.nocca + result.nvira;
        const int nmob = result.noccb + result.nvirb;
        Eigen::MatrixXd dm1a = Eigen::MatrixXd::Zero(nmoa, nmoa);
        Eigen::MatrixXd dm1b = Eigen::MatrixXd::Zero(nmob, nmob);
        // Unlike RHF, the unrestricted reference starts from one occupied
        // electron per occupied spin orbital, so the identity contribution is
        // spin-resolved from the start.
        dm1a.topLeftCorner(result.nocca, result.nocca) =
            Eigen::MatrixXd::Identity(result.nocca, result.nocca) + dooa;
        dm1a.bottomRightCorner(result.nvira, result.nvira) = dvva;
        dm1b.topLeftCorner(result.noccb, result.noccb) =
            Eigen::MatrixXd::Identity(result.noccb, result.noccb) + doob;
        dm1b.bottomRightCorner(result.nvirb, result.nvirb) = dvvb;

        if (ao_repr)
            return std::make_pair(
                Eigen::MatrixXd(result.mo_coeff_alpha * dm1a * result.mo_coeff_alpha.transpose()),
                Eigen::MatrixXd(result.mo_coeff_beta * dm1b * result.mo_coeff_beta.transpose()));
        return std::make_pair(dm1a, dm1b);
    }
} // namespace HartreeFock::Correlation
