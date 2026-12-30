#include "dh_integrals.h"

#include <limits>

#include <algorithm>

#include "gradient/gradient.h"
#include "gradient/two_electron_gradient.h"
#include "integrals/os.h"
#include "post_hf/integrals.h"
#include "post_hf/ri/ri_eri.h"

namespace DFT
{
    namespace
    {
        std::expected<std::vector<int>, std::string>
        dh_eq33_basis_function_atoms(const HartreeFock::Calculator &calculator)
        {
            const int nbasis = static_cast<int>(calculator._shells.nbasis());
            const auto &basis_functions = calculator._shells._basis_functions;
            if (static_cast<int>(basis_functions.size()) != nbasis)
                return std::unexpected("DH Eq. 33 derivatives: basis-function list does not match AO dimension.");
            std::vector<int> bf_atom(static_cast<std::size_t>(nbasis), -1);
            for (int mu = 0; mu < nbasis; ++mu)
            {
                const Eigen::Vector3d center = basis_functions[static_cast<std::size_t>(mu)]._shell->_center;
                double closest_distance_squared = std::numeric_limits<double>::infinity();
                int closest_atom = -1;
                for (std::size_t atom = 0; atom < calculator._molecule.natoms; ++atom)
                {
                    const Eigen::Vector3d atom_center = calculator._molecule._standard.row(
                        static_cast<Eigen::Index>(atom)).transpose();
                    const double distance_squared = (center - atom_center).squaredNorm();
                    if (distance_squared < closest_distance_squared)
                    {
                        closest_distance_squared = distance_squared;
                        closest_atom = static_cast<int>(atom);
                    }
                }
                if (closest_atom < 0 || closest_distance_squared > 1e-18)
                    return std::unexpected("DH Eq. 33 derivatives: could not assign AO basis function to a nucleus.");
                bf_atom[static_cast<std::size_t>(mu)] = closest_atom;
            }
            return bf_atom;
        }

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

        std::expected<Gradient::DHEq33TwoElectronGradient, std::string>
        contract_dh_eq33_two_electron_direct(
            const HartreeFock::Calculator &calculator,
            const Gradient::DHEq33TwoParticleSource &source)
        {
            if (calculator._molecule.natoms == 0 || calculator._shells.nbasis() == 0)
                return std::unexpected("DH Eq. 33 direct ERI contraction requires a nonempty AO basis and molecule.");
            const int nbasis = static_cast<int>(calculator._shells.nbasis());
            if (source.n_ao != nbasis || !source.well_formed())
                return std::unexpected("DH Eq. 33 direct ERI contraction: invalid AO two-particle source.");
            auto bf_atom = dh_eq33_basis_function_atoms(calculator);
            if (!bf_atom) return std::unexpected(bf_atom.error());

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

            // Eq. (47), the pair density, streamed in AO tiles from the
            // amplitudes (no AO four-index tensor).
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
            const auto &basis_functions = calculator._shells._basis_functions;
            const auto accumulate = [&](int mu, int nu, int ka, int ta, double pair)
            {
                const HartreeFock::ShellPair left(
                    basis_functions[static_cast<std::size_t>(mu)], basis_functions[static_cast<std::size_t>(nu)]);
                const HartreeFock::ShellPair right(
                    basis_functions[static_cast<std::size_t>(ka)], basis_functions[static_cast<std::size_t>(ta)]);
                const auto derivative = HartreeFock::ObaraSaika::_compute_eri_deriv_elem(left, right);
                const int centers[4] = {
                    (*bf_atom)[static_cast<std::size_t>(mu)], (*bf_atom)[static_cast<std::size_t>(nu)],
                    (*bf_atom)[static_cast<std::size_t>(ka)], (*bf_atom)[static_cast<std::size_t>(ta)]};
                // d(ERI) is eightfold symmetric, so contracting it with the
                // literal raw coefficient needs no symmetrized tensor.
                for (int center = 0; center < 4; ++center)
                    for (int q = 0; q < 3; ++q)
                    {
                        const Eigen::Index coordinate = 3 * static_cast<Eigen::Index>(centers[center]) + q;
                        out.nonseparable(coordinate) += pair * derivative[3 * center + q];
                    }
            };
            const auto tiled = Gradient::for_each_dh_pair_ao_block(
                nbasis, source.pair,
                source.occupied_tile, source.mu_tile, source.nu_tile, source.kappa_tile, source.tau_tile,
                [&accumulate](int mu_begin, int mu_count, int nu_begin, int nu_count,
                    int kappa_begin, int kappa_count, int tau_begin, int tau_count,
                    const std::vector<double> &tile)
                -> std::expected<void, std::string>
                {
                    const std::size_t suffix = static_cast<std::size_t>(nu_count)*kappa_count*tau_count;
                    if (tile.size() != static_cast<std::size_t>(mu_count) * suffix)
                        return std::unexpected("DH Eq. 33 direct ERI contraction: invalid pair tile extent.");
                    for (int local_mu = 0; local_mu < mu_count; ++local_mu)
                        for (int local_nu = 0; local_nu < nu_count; ++local_nu)
                            for (int local_ka = 0; local_ka < kappa_count; ++local_ka)
                                for (int local_ta = 0; local_ta < tau_count; ++local_ta)
                                {
                                    const std::size_t index =
                                        ((static_cast<std::size_t>(local_mu) * nu_count + local_nu) * kappa_count + local_ka) * tau_count + local_ta;
                                    accumulate(mu_begin + local_mu, nu_begin + local_nu,
                                        kappa_begin + local_ka, tau_begin + local_ta, tile[index]);
                                }
                    return {};
                }, source.workspace);
            if (!tiled) return std::unexpected(tiled.error());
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
    build_dh_eq33_derivative_integrals(const HartreeFock::Calculator &calculator)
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
        out.direct_two_electron = [&calculator](const Gradient::DHEq33TwoParticleSource &source)
        { return contract_dh_eq33_two_electron_direct(calculator, source); };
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
