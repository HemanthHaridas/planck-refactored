#include "dh_integrals.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "gradient/gradient.h"
#include "base/mpi_env.h"
#include "gradient/two_electron_gradient.h"
#include "post_hf/integrals.h"
#include "post_hf/ri/ri_eri.h"

namespace DFT
{
    namespace
    {
        std::expected<Gradient::DHEq33OneElectronOverlapGradient, std::string>
        contract_dh_eq33_one_electron_overlap_direct(
            const HartreeFock::Calculator &calculator,
            const Eigen::Ref<const Eigen::MatrixXd> &relaxed_ao,
            const Eigen::Ref<const Eigen::MatrixXd> &overlap_ao)
        {
            // Cartesian AO matrices in any basis_type: a spherical run lifts its
            // densities before they reach here (compute_analytic_dh_gradient).
            if (calculator._molecule.natoms == 0 || calculator._shells.nbasis() == 0)
                return std::unexpected("DH Eq. 33 direct h/S contraction requires a nonempty AO basis and molecule.");
            const int nbasis = static_cast<int>(calculator._shells.nbasis());
            if (relaxed_ao.rows() != nbasis || relaxed_ao.cols() != nbasis ||
                overlap_ao.rows() != nbasis || overlap_ao.cols() != nbasis ||
                !relaxed_ao.allFinite() || !overlap_ao.allFinite())
                return std::unexpected("DH Eq. 33 direct h/S contraction: invalid AO density dimensions.");
            // Σ D dh/dR and Σ W dS/dR; only the symmetric parts of D and W enter.
            auto g = HartreeFock::Gradient::one_electron_gradient(
                calculator, build_shellpairs(calculator._shells), relaxed_ao, overlap_ao);
            if (!g) return std::unexpected("DH Eq. 33 direct h/S contraction: " + g.error());

            const int ncoord = static_cast<int>(3 * calculator._molecule.natoms);
            Gradient::DHEq33OneElectronOverlapGradient out{
                Eigen::VectorXd::Zero(ncoord), Eigen::VectorXd::Zero(ncoord)};
            const Eigen::MatrixXd core = g->core();
            for (Eigen::Index atom = 0; atom < core.rows(); ++atom)
                for (int q = 0; q < 3; ++q)
                {
                    out.one_electron(3 * atom + q) = core(atom, q);
                    out.overlap(3 * atom + q) = g->overlap(atom, q);
                }
            return out;
        }

        // Eq. (47) under RI: sum over ordered quartets of the pair density
        // against the fitted derivative d(mu nu|kappa tau)_fit. Each channel is
        // an RI pair block streamed by occupied tile (no amplitude copy), in
        // the working basis, symmetrized bra <-> ket; build_ri_two_electron_
        // gradient returns 1/2 sum G d for the bra-symmetrized G =
        // P + P(mu<->nu), which is sum P d, so the weight is 1. Needs the RI cache the PT2 energy and
        // the Eq. 40 sectors primed at this geometry.
        std::expected<Eigen::VectorXd, std::string> contract_dh_eq47_fitted(
            const HartreeFock::Calculator &calculator, const std::vector<Gradient::DHPairChannel> &channels)
        {
            namespace RI = HartreeFock::Correlation::RI;
            if (calculator._ri_pair_factors.size() == 0 || !calculator._ri_metric_factor)
                return std::unexpected("DH Eq. 47 RI contraction: the RI cache is not primed.");
            const auto nwork = static_cast<Eigen::Index>(calculator.working_nbasis());
            std::vector<RI::PairDensityBlock> blocks;
            for (const auto &c : channels)
            {
                if (c.empty()) continue;
                if (!c.c_s_working || !c.c_t_working || c.c_s_working->rows() != nwork ||
                    c.c_t_working->rows() != nwork || c.c_s_working->cols() != c.n_occ_s + c.n_virt_s ||
                    c.c_t_working->cols() != c.n_occ_t + c.n_virt_t || !c.fill_amplitudes)
                    return std::unexpected("DH Eq. 47 RI contraction: a pair channel has no working-basis MOs.");
                RI::PairDensityBlock b;
                b.bra_occ = c.c_s_working->leftCols(c.n_occ_s);
                b.bra_virt = c.c_s_working->rightCols(c.n_virt_s);
                b.ket_occ = c.c_t_working->leftCols(c.n_occ_t);
                b.ket_virt = c.c_t_working->rightCols(c.n_virt_t);
                b.weight = 1.0;
                b.fill = c.fill_amplitudes;
                // A UKS ab channel (alpha bra, beta ket) is not bra <-> ket
                // symmetric; the four-centre path never needed that.
                b.symmetrize = true;
                blocks.push_back(std::move(b));
            }
            const auto [gamma3, x_proj] = RI::build_ri_gamma3_from_pair_blocks(calculator, blocks);
            auto g = RI::build_ri_two_electron_gradient(calculator, gamma3, x_proj, /*bra_prefolded=*/true);
            if (!g) return std::unexpected("DH Eq. 47 RI contraction: " + g.error());
            Eigen::VectorXd out = Eigen::VectorXd::Zero(3 * g->rows());
            for (Eigen::Index atom = 0; atom < g->rows(); ++atom)
                for (int q = 0; q < 3; ++q)
                    out(3 * atom + q) = (*g)(atom, q);
            return out;
        }

        // Eq. (47) on four-centre integrals: sum over ordered AO quartets of
        // P(mu nu|kappa tau) d(mu nu|kappa tau)/dR, through the shared gradient
        // loop, with P built for a few bra shells at a time
        // (docs/DH_GRADIENT_PARALLEL_SCOPE.md step 4). For each bra AO pair
        // (mu <= nu) of a batch the builder stores
        //   G(kappa, tau) = P summed over mu<->nu, kappa<->tau and bra<->ket,
        // the folded density the loop reads. Bra <-> ket is built from both sides
        // of every channel, because a UKS alpha-beta channel is not symmetric.
        // Per batch: one pass over the amplitudes, then matrix products,
        //   H(mu) = C_mu A   nb o^2 v^2,   X = H(mu) C_nu   nb^2 o v^2,
        //   G = C_o X C_v^T   nb^3 o v + nb^4 o.
        // MPI: a rank takes whole first shells round-robin, amplitude products
        // included.
        // ponytail: a batch is at least one first shell, up to 15 nb^3 doubles
        // (G shell); split it by second shell if that ever exceeds memory. The
        // conventional route holds the nb^4 AO tensor anyway. A symmetric
        // channel's second side repeats the first; skip it if it ever shows.
        std::expected<Eigen::VectorXd, std::string> contract_dh_eq47_direct(
            const HartreeFock::Calculator &calculator,
            const std::vector<Gradient::DHPairChannel> &channels, std::size_t budget_bytes)
        {
            using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
            const auto n = static_cast<Eigen::Index>(calculator._shells.nbasis());
            const auto nb = static_cast<std::size_t>(n);
            std::vector<const Gradient::DHPairChannel *> active;
            std::size_t half_elements = 0; // of H, per bra AO
            for (const auto &c : channels)
            {
                if (c.n_occ_s < 0 || c.n_virt_s < 0 || c.n_occ_t < 0 || c.n_virt_t < 0)
                    return std::unexpected("DH Eq. 47: negative pair-channel extent.");
                if (c.empty()) continue;
                if (!c.c_s || !c.c_t || !c.fill_amplitudes || c.c_s->rows() != n || c.c_t->rows() != n ||
                    c.c_s->cols() != c.n_occ_s + c.n_virt_s || c.c_t->cols() != c.n_occ_t + c.n_virt_t ||
                    !c.c_s->allFinite() || !c.c_t->allFinite())
                    return std::unexpected("DH Eq. 47: invalid pair-channel coefficients or amplitudes.");
                active.push_back(&c);
                half_elements += static_cast<std::size_t>(c.n_occ_s + c.n_virt_s) * c.n_occ_t * c.n_virt_t +
                                 static_cast<std::size_t>(c.n_occ_t + c.n_virt_t) * c.n_occ_s * c.n_virt_s;
            }

            const auto shell_pairs = build_shellpairs(calculator._shells);
            std::vector<const HartreeFock::ContractedView *> views;
            const auto shells = HartreeFock::Integrals::fused_shell_groups(shell_pairs, nb, views);
            const HartreeFock::Mpi::Stripe stripe;
            std::vector<std::size_t> mine;
            for (std::size_t s = 0; s < shells.size(); ++s)
                if (stripe.owns(s)) mine.push_back(s);

            Eigen::MatrixXd gradient = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(calculator._molecule.natoms), 3);
            std::string error;
            // H of one channel at one bra AO mu. bra side, columns jb:
            //   ho(i, jb) = sum_a C_s(mu, a) A(ia, jb),  hv(a, jb) = sum_i C_s(mu, i) A(ia, jb);
            // ket side, rows ia, the same with s <-> t:
            //   ko(ia, j) = sum_b C_t(mu, b) A(ia, jb),  kv(ia, b) = sum_j C_t(mu, j) A(ia, jb).
            struct Half { RowMatrix ho, hv, ko, kv; };
            for (std::size_t next = 0; next < mine.size() && error.empty();)
            {
                HartreeFock::Gradient::BraSubset subset(nb, 0);
                std::vector<Eigen::Index> bra; // the batch's first AOs
                for (std::size_t elements = 0; next < mine.size(); ++next)
                {
                    const auto &shell = shells[mine[next]];
                    std::size_t more = 0;
                    for (std::size_t c = 0; c < shell.n_components; ++c)
                        more += (nb - shell.first_ao - c) * nb * nb + half_elements;
                    if (!bra.empty() && (elements + more) * sizeof(double) > budget_bytes) break;
                    elements += more;
                    for (std::size_t c = 0; c < shell.n_components; ++c)
                    {
                        bra.push_back(static_cast<Eigen::Index>(shell.first_ao + c));
                        subset[shell.first_ao + c] = 1;
                    }
                }
                const auto nbra = static_cast<Eigen::Index>(bra.size());
                std::vector<Eigen::Index> slot(nb, -1);
                std::vector<std::pair<Eigen::Index, Eigen::Index>> pairs; // (position in bra, nu)
                std::vector<std::vector<double>> folded(bra.size());      // [nu - mu][kappa][tau]
                for (Eigen::Index m = 0; m < nbra; ++m)
                {
                    slot[static_cast<std::size_t>(bra[m])] = m;
                    folded[m].assign((nb - bra[m]) * nb * nb, 0.0);
                    for (Eigen::Index nu = bra[m]; nu < n; ++nu) pairs.emplace_back(m, nu);
                }

                for (const auto *c : active)
                {
                    const Eigen::Index os = c->n_occ_s, vs = c->n_virt_s, ot = c->n_occ_t, vt = c->n_virt_t;
                    const auto so = c->c_s->leftCols(os), sv = c->c_s->rightCols(vs);
                    const auto to = c->c_t->leftCols(ot), tv = c->c_t->rightCols(vt);
                    std::vector<Half> half(bra.size());
                    for (auto &h : half)
                    {
                        h.ho.setZero(os, ot * vt);
                        h.hv.setZero(vs, ot * vt);
                        h.ko.setZero(os * vs, ot);
                        h.kv.setZero(os * vs, vt);
                    }
                    RowMatrix a(vs, ot * vt); // A(i a, j b) at one i
                    for (Eigen::Index i = 0; i < os; ++i)
                    {
                        c->fill_amplitudes(static_cast<int>(i), 1, a.data());
#pragma omp parallel for schedule(static)
                        for (Eigen::Index m = 0; m < nbra; ++m)
                        {
                            const Eigen::Index mu = bra[m];
                            Half &h = half[m];
                            h.ho.row(i).noalias() = sv.row(mu) * a;
                            h.hv += so(mu, i) * a;
                            for (Eigen::Index v = 0; v < vs; ++v)
                            {
                                const Eigen::Map<const RowMatrix> jb(a.row(v).data(), ot, vt);
                                h.ko.row(i * vs + v).noalias() = tv.row(mu) * jb.transpose();
                                h.kv.row(i * vs + v).noalias() = to.row(mu) * jb;
                            }
                        }
                    }
                    // Each pair is one thread's own output, so the result does not
                    // depend on the thread count.
#pragma omp parallel for schedule(dynamic, 4)
                    for (std::size_t p = 0; p < pairs.size(); ++p)
                    {
                        const auto [m, nu] = pairs[p];
                        const Half &h = half[m];
                        Eigen::Map<Eigen::MatrixXd> g(folded[m].data() + (nu - bra[m]) * n * n, n, n);
                        // X(jb) and X(ia), each for the bra summed over mu <-> nu.
                        const Eigen::RowVectorXd xt = so.row(nu) * h.ho + sv.row(nu) * h.hv;
                        const Eigen::VectorXd xs = h.ko * to.row(nu).transpose() + h.kv * tv.row(nu).transpose();
                        const Eigen::Map<const RowMatrix> jb(xt.data(), ot, vt), ia(xs.data(), os, vs);
                        const Eigen::MatrixXd ket = to * (jb * tv.transpose()), bra_side = so * (ia * sv.transpose());
                        g += ket + ket.transpose() + bra_side + bra_side.transpose();
                    }
                }
                for (const auto &g : folded)
                    if (!std::all_of(g.begin(), g.end(), [](double x) { return std::isfinite(x); }))
                        error = "DH Eq. 47: nonfinite pair density.";
                if (!error.empty()) break;

                // The loop returns 1/4 of its sum, and wants each distinct
                // permutation once: G counts them twice per coinciding index pair.
                auto part = HartreeFock::Gradient::two_electron_gradient_folded(
                    calculator, shell_pairs,
                    [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l)
                    {
                        const double weight = (i == j ? 2.0 : 4.0) * (k == l ? 0.5 : 1.0) * (i == k && j == l ? 0.5 : 1.0);
                        return weight * folded[static_cast<std::size_t>(slot[i])][((j - i) * nb + k) * nb + l];
                    },
                    HartreeFock::ERIKernel::Coulomb, 0.0, &subset);
                if (part) gradient += *part;
                else error = "DH Eq. 47: " + part.error();
            }
            if (HartreeFock::Mpi::any_rank(!error.empty()))
                return std::unexpected(error.empty() ? "DH Eq. 47 failed on another MPI rank." : error);
            HartreeFock::Mpi::allreduce_inplace(gradient.data(), static_cast<std::size_t>(gradient.size()));
            Eigen::VectorXd out(3 * gradient.rows());
            for (Eigen::Index atom = 0; atom < gradient.rows(); ++atom)
                for (int q = 0; q < 3; ++q)
                    out(3 * atom + q) = gradient(atom, q);
            return out;
        }

        std::expected<Gradient::DHEq33TwoElectronGradient, std::string>
        contract_dh_eq33_two_electron_direct(
            const HartreeFock::Calculator &calculator,
            const Gradient::DHEq33TwoParticleSource &source, std::size_t pair_density_bytes)
        {
            if (calculator._molecule.natoms == 0 || calculator._shells.nbasis() == 0)
                return std::unexpected("DH Eq. 33 direct ERI contraction requires a nonempty AO basis and molecule.");
            const int nbasis = static_cast<int>(calculator._shells.nbasis());
            if (source.n_ao != nbasis || !source.well_formed())
                return std::unexpected("DH Eq. 33 direct ERI contraction: invalid AO two-particle source.");

            const int ncoord = static_cast<int>(3 * calculator._molecule.natoms);
            Gradient::DHEq33TwoElectronGradient out{
                Eigen::VectorXd::Zero(ncoord), Eigen::VectorXd::Zero(ncoord)};

            // Eq. (46), separable. Under RI-JK on the fitted derivative, the
            // operator the SCF and the response used.
            if (calculator._scf._ri_jk)
            {
                auto fitted = DHFittedJK::make(calculator);
                if (!fitted) return std::unexpected(fitted.error());
                auto sep = fitted->separable_gradient(source);
                if (!sep) return std::unexpected(sep.error());
                out.separable = std::move(*sep);
            }
            else
            {
            // Σ over ordered AO quartets of Γ d(μν|κτ), through the shared
            // screened, threaded SCF gradient loop, which returns ¼ of that sum.
            const auto separable = HartreeFock::Gradient::two_electron_gradient(
                calculator, build_shellpairs(calculator._shells),
                [&source](std::size_t mu, std::size_t nu, std::size_t ka, std::size_t ta)
                {
                    return 4.0 * source.separable(static_cast<int>(mu), static_cast<int>(nu),
                                                  static_cast<int>(ka), static_cast<int>(ta));
                });
            if (!separable) return std::unexpected("DH Eq. 33 separable ERI contraction: " + separable.error());
            for (Eigen::Index atom = 0; atom < separable->rows(); ++atom)
                for (int q = 0; q < 3; ++q)
                    out.separable(3 * atom + q) = (*separable)(atom, q);
            }

            // Eq. (47), the pair density, from the amplitudes (no AO
            // four-index tensor).
            const bool any_pair = std::any_of(source.pair.begin(), source.pair.end(),
                [](const Gradient::DHPairChannel &c) { return !c.empty(); });
            if (!any_pair) return out;
            if (calculator._mp2.use_ri)
            {
                auto pair = contract_dh_eq47_fitted(calculator, source.pair);
                if (!pair) return std::unexpected(pair.error());
                out.nonseparable = std::move(*pair);
                return out;
            }
            auto pair = contract_dh_eq47_direct(calculator, source.pair, pair_density_bytes);
            if (!pair) return std::unexpected(pair.error());
            out.nonseparable = std::move(*pair);
            return out;
        }
    }

    std::expected<DHFittedJK, std::string> DHFittedJK::make(const HartreeFock::Calculator &calculator)
    {
        namespace RI = HartreeFock::Correlation::RI;
        const auto n = static_cast<Eigen::Index>(calculator.working_nbasis());
        if (!calculator._ri_metric_factor || calculator._ri_pair_factors.rows() != n * (n + 1) / 2)
            return std::unexpected("DH fitted J/K: the RI-JK cache is not ready at this geometry.");
        DHFittedJK out;
        out.calculator_ = &calculator;
        if (calculator._shells._spherical)
        {
            const Eigen::MatrixXd &c = calculator._shells._cart_to_sph; // working x Cartesian
            if (c.rows() != n || c.cols() != static_cast<Eigen::Index>(calculator._shells.nbasis()))
                return std::unexpected("DH fitted J/K: the spherical transform does not match the basis.");
            const Eigen::MatrixXd g = c * c.transpose();
            out.to_working_ = g.llt().solve(c);
        }
        out.unpacked_ = std::make_shared<const std::vector<Eigen::MatrixXd>>(RI::build_ri_3index_unpacked(calculator));
        return out;
    }

    Eigen::MatrixXd DHFittedJK::working(const Eigen::MatrixXd &m) const
    {
        return to_working_.size() ? Eigen::MatrixXd(to_working_ * m * to_working_.transpose()) : m;
    }

    Eigen::MatrixXd DHFittedJK::cartesian(const Eigen::MatrixXd &m) const
    {
        return to_working_.size() ? Eigen::MatrixXd(to_working_.transpose() * m * to_working_) : m;
    }

    Eigen::MatrixXd DHFittedJK::coulomb(const Eigen::MatrixXd &d) const
    {
        // J depends on the symmetric part only; build_ri_j reads a symmetric D.
        const Eigen::MatrixXd w = working(d);
        return cartesian(HartreeFock::Correlation::RI::build_ri_j(*calculator_, 0.5 * (w + w.transpose())));
    }

    Eigen::MatrixXd DHFittedJK::exchange(const Eigen::MatrixXd &d) const
    {
        // K = sum_Q B[Q] D B[Q], valid for any D.
        return cartesian(HartreeFock::Correlation::RI::build_ri_k(*calculator_, working(d), unpacked_.get()));
    }

    std::expected<Eigen::VectorXd, std::string>
    DHFittedJK::separable_gradient(const Gradient::DHEq33TwoParticleSource &source) const
    {
        namespace RI = HartreeFock::Correlation::RI;
        // f(X, terms) = build_ri_scf_two_electron_gradient(X, 0, terms) is
        // 1/4 sum over ordered quartets of Gamma(X) d with
        // Gamma = 2 X(mu nu)X(kappa tau) - 2k X(mu kappa)X(nu tau): quadratic in
        // X, so its bilinear part gives each Eq. (46) piece,
        //   sum D(mu nu)P(kappa tau) d = C(D+P) - C(D) - C(P),  C = f(., {}),
        //   sum D(mu kappa)P(nu tau) d = -[E(D+P) - E(D) - E(P)],  E = f(., {K}) - C.
        // ponytail: 3 + 6 RI gradient passes per exchange term; a bilinear
        // three-index density would take one, if this ever shows in a profile.
        const auto zero = [&](const Eigen::MatrixXd &w) { return Eigen::MatrixXd::Zero(w.rows(), w.cols()); };
        const std::vector<RI::RIExchangeTerm> none, unit{{HartreeFock::ERIKernel::Coulomb, 1.0, 0.0}};
        const auto f = [&](const Eigen::MatrixXd &w, const std::vector<RI::RIExchangeTerm> &terms)
        { return RI::build_ri_scf_two_electron_gradient(*calculator_, w, zero(w), terms); };
        const auto bilinear = [&](const Eigen::MatrixXd &d, const Eigen::MatrixXd &p,
                                  const std::vector<RI::RIExchangeTerm> &terms)
            -> std::expected<Eigen::MatrixXd, std::string>
        {
            const Eigen::MatrixXd dw = working(d), pw = working(p);
            auto a = f(dw + pw, terms), b = f(dw, terms), c = f(pw, terms);
            if (!a || !b || !c) return std::unexpected(!a ? a.error() : !b ? b.error() : c.error());
            return Eigen::MatrixXd(*a - *b - *c);
        };
        auto total = bilinear(source.coulomb_d, source.coulomb_p, none);
        if (!total) return std::unexpected("DH Eq. 46 RI: " + total.error());
        for (const auto &x : source.exchange)
        {
            auto with_k = bilinear(x.d, x.p, unit), without = bilinear(x.d, x.p, none);
            if (!with_k || !without)
                return std::unexpected("DH Eq. 46 RI: " + (!with_k ? with_k.error() : without.error()));
            *total -= x.factor * (*with_k - *without);
        }
        Eigen::VectorXd out(3 * total->rows());
        for (Eigen::Index atom = 0; atom < total->rows(); ++atom)
            for (int q = 0; q < 3; ++q)
                out(3 * atom + q) = (*total)(atom, q);
        return out;
    }

    std::expected<DHFittedResponse, std::string> make_dh_fitted_response(const HartreeFock::Calculator &calculator)
    {
        if (!calculator._scf._ri_jk)
            return DHFittedResponse{};
        auto fitted = DHFittedJK::make(calculator);
        if (!fitted) return std::unexpected(fitted.error());
        const auto shared = std::make_shared<const DHFittedJK>(std::move(*fitted));
        return DHFittedResponse{
            [shared](const Eigen::Ref<const Eigen::MatrixXd> &d) -> std::expected<Eigen::MatrixXd, std::string>
            { return shared->coulomb(Eigen::MatrixXd(d)); },
            [shared](const Eigen::Ref<const Eigen::MatrixXd> &d) -> std::expected<Eigen::MatrixXd, std::string>
            { return shared->exchange(Eigen::MatrixXd(d)); }};
    }

    std::expected<Gradient::DHEq33NonXCDerivatives, std::string>
    build_dh_eq33_derivative_integrals(const HartreeFock::Calculator &calculator, std::size_t pair_density_bytes)
    {
        // The derivative kernels are Cartesian; their inputs are Cartesian AO
        // matrices in any basis_type (the caller lifts a spherical run's).
        if (calculator._molecule.natoms == 0 || calculator._shells.nbasis() == 0)
            return std::unexpected("DH Eq. 33 derivatives require a nonempty AO basis and molecule.");
        Gradient::DHEq33NonXCDerivatives out;
        out.direct_one_electron_overlap = [&calculator](
            const Eigen::Ref<const Eigen::MatrixXd> &relaxed_ao,
            const Eigen::Ref<const Eigen::MatrixXd> &overlap_ao)
        { return contract_dh_eq33_one_electron_overlap_direct(calculator, relaxed_ao, overlap_ao); };
        out.direct_two_electron = [&calculator, pair_density_bytes](const Gradient::DHEq33TwoParticleSource &source)
        { return contract_dh_eq33_two_electron_direct(calculator, source, pair_density_bytes); };
        return out;
    }

    std::expected<DHEq40IntegralSource, std::string>
    dh_eq40_integral_source(HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs, std::vector<double> &storage)
    {
        DHEq40IntegralSource source;
        source.nao = calculator.working_nbasis();
        if (calculator._mp2.use_ri)
        {
            auto ready = HartreeFock::Correlation::RI::ensure_ri_3c_ready(calculator);
            if (!ready) return std::unexpected("DH Eq. 40 RI factors: " + ready.error());
            source.pair_factors = &HartreeFock::Correlation::RI::build_ri_pair_factors(calculator);
            return source;
        }
        source.eri_ao = &HartreeFock::Correlation::ensure_eri(calculator, shell_pairs, storage, "DH Eq. 40:");
        return source;
    }

    std::expected<Gradient::DHMolecularERIBlocks, std::string>
    build_dh_eq40_mo_eri_blocks(const DHEq40IntegralSource &source,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ_2,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt_2)
    {
        const std::size_t nao = source.nao;
        const auto rows=static_cast<Eigen::Index>(nao);
        const bool conventional = source.eri_ao != nullptr;
        const std::size_t npair = nao * (nao + 1) / 2;
        if (nao==0 || conventional == (source.pair_factors != nullptr) ||
            (conventional && source.eri_ao->size()!=nao*nao*nao*nao) ||
            (!conventional && static_cast<std::size_t>(source.pair_factors->rows())!=npair) ||
            c_occ.rows()!=rows || c_virt.rows()!=rows || c_occ_2.rows()!=rows || c_virt_2.rows()!=rows)
            return std::unexpected("DH Eq. 40 MO sectors: invalid integral source or coefficient dimensions.");
        Gradient::DHMolecularERIBlocks out;
        out.n_occ=static_cast<int>(c_occ.cols()); out.n_virt=static_cast<int>(c_virt.cols());
        out.n_occ_2=static_cast<int>(c_occ_2.cols()); out.n_virt_2=static_cast<int>(c_virt_2.cols());
        const Eigen::MatrixXd o1=c_occ,v1=c_virt,o2=c_occ_2,v2=c_virt_2;
        // An empty frame (e.g. a spin with no electrons) gives an empty sector.
        const auto empty=[](const Eigen::MatrixXd &c1,const Eigen::MatrixXd &c2,
            const Eigen::MatrixXd &c3,const Eigen::MatrixXd &c4)
        { return !c1.cols() || !c2.cols() || !c3.cols() || !c4.cols(); };
        if (conventional)
        {
            const auto sector=[&](const Eigen::MatrixXd &c1,const Eigen::MatrixXd &c2,
                const Eigen::MatrixXd &c3,const Eigen::MatrixXd &c4)
            {
                if (empty(c1,c2,c3,c4)) return std::vector<double>();
                return HartreeFock::Correlation::transform_eri(*source.eri_ao,nao,c1,c2,c3,c4);
            };
            out.ovov=sector(o1,v1,o2,v2);
            out.vvov=sector(v1,v1,o2,v2);
            out.ooov=sector(o1,o1,o2,v2);
            out.ovvv=sector(o1,v1,v2,v2);
            out.ovoo=sector(o1,v1,o2,o2);
            return out;
        }
        // Fitted MO blocks B_(pq),Q, rows p*n_q + q, built once per pair of
        // orbital spaces. A sector (pq|rs) is the row-major (pq),(rs) array of
        // B_pq B_rsᵀ, i.e. the column-major storage of B_rs B_pqᵀ (fitted_gram,
        // which also sums over MPI ranks).
        using HartreeFock::Correlation::RI::build_ri_mo_block;
        const Eigen::MatrixXd &factors=*source.pair_factors;
        const auto block=[&](const Eigen::MatrixXd &a,const Eigen::MatrixXd &b)
        { return a.cols() && b.cols() ? build_ri_mo_block(factors,a,b) : Eigen::MatrixXd(); };
        const Eigen::MatrixXd oo1=block(o1,o1), ov1=block(o1,v1), vv1=block(v1,v1);
        const Eigen::MatrixXd oo2=block(o2,o2), ov2=block(o2,v2), vv2=block(v2,v2);
        const auto sector=[&](const Eigen::MatrixXd &bra,const Eigen::MatrixXd &ket,bool is_empty)
        {
            if (is_empty) return std::vector<double>();
            const Eigen::MatrixXd g=HartreeFock::Correlation::RI::fitted_gram(ket,bra);
            return std::vector<double>(g.data(),g.data()+g.size());
        };
        out.ovov=sector(ov1,ov2,empty(o1,v1,o2,v2));
        out.vvov=sector(vv1,ov2,empty(v1,v1,o2,v2));
        out.ooov=sector(oo1,ov2,empty(o1,o1,o2,v2));
        out.ovvv=sector(ov1,vv2,empty(o1,v1,v2,v2));
        out.ovoo=sector(ov1,oo2,empty(o1,v1,o2,o2));
        return out;
    }
} // namespace DFT
