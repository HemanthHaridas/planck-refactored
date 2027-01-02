#include "ks_orbital_hessian.h"
#include "base/rotation_block.h"
#include <limits>
#include <memory>
#include <vector>
#include "analytic_hessian.h"
#include "response_packing.h"
#include "integrals/base.h"
#include "basis/spherical.h"
#include "post_hf/ri/ri_eri.h"

namespace DFT
{
    namespace
    {
        bool spherical(const HartreeFock::Basis *basis) { return basis && basis->_spherical; }

        using HartreeFock::BasisFunctions::mos_to_cartesian;

        // Fitted J/K response for one symmetric working-basis trial density
        // (docs/RI_JK_ROUTINE.md steps 14, 17). The exchange is the SCF's own
        // term split (RI::ri_exchange_terms), each term from its own fit; the
        // unpacked factors are built once per operator. The RI builders take
        // and return working-basis matrices, so the caller packs them with the
        // working MOs.
        struct RiResponse
        {
            const HartreeFock::Calculator *calc = nullptr;
            struct Term
            {
                double coefficient = 0.0;
                std::shared_ptr<const std::vector<Eigen::MatrixXd>> unpacked;
            };
            std::vector<Term> exchange;

            static std::expected<RiResponse, std::string> make(const HartreeFock::Calculator *calc,
                                                               double c_fr, double c_sr, double omega)
            {
                namespace RI = HartreeFock::Correlation::RI;
                RiResponse r{calc, {}};
                if (!calc)
                    return r;
                if (calc->_ri_pair_factors.size() == 0)
                    return std::unexpected("orbital Hessian: RI-JK cache is not ready");
                for (const auto &t : RI::ri_exchange_terms(c_fr, c_sr, omega))
                {
                    const RI::RIFit fit = RI::find_ri_fit(*calc, t.kernel, t.omega);
                    if (!fit.factors)
                        return std::unexpected("orbital Hessian: the attenuated RI fit is not ready");
                    r.exchange.push_back({t.coefficient, std::make_shared<const std::vector<Eigen::MatrixXd>>(
                                                             RI::build_ri_3index_unpacked(*calc, *fit.factors))});
                }
                return r;
            }
            Eigen::MatrixXd J(const Eigen::MatrixXd &D) const
            {
                return HartreeFock::Correlation::RI::build_ri_j(*calc, D);
            }
            // Σ_t c_t K_t(D): the full exact-exchange response, already scaled.
            Eigen::MatrixXd K(const Eigen::MatrixXd &D) const
            {
                Eigen::MatrixXd K = Eigen::MatrixXd::Zero(D.rows(), D.cols());
                for (const auto &t : exchange)
                    K.noalias() += t.coefficient * HartreeFock::Correlation::RI::build_ri_k(*calc, D, t.unpacked.get());
                return K;
            }
        };

        std::expected<void, std::string> check_mo_rows(const HartreeFock::Basis &basis,
                                                       std::initializer_list<const Eigen::MatrixXd *> mos)
        {
            for (const Eigen::MatrixXd *C : mos)
                if (C->rows() != basis._cart_to_sph.rows())
                    return std::unexpected("orbital Hessian: MO coefficients are not in the working basis");
            return {};
        }
    }

    std::expected<std::function<Eigen::VectorXd(const Eigen::VectorXd &)>, std::string>
    build_ks_orbital_hessian_op(const KsOrbitalHessianInputs &in_working)
    {
        KsOrbitalHessianInputs in = in_working;
        // Working-basis MOs for the RI response, before the Cartesian lift.
        const Eigen::MatrixXd Co_w = in.C_occ, Cv_w = in.C_virt;
        auto ri_made = RiResponse::make(in.ri, in.full_range_exchange_coefficient,
                                        in.short_range_exchange_coefficient, in.range_separation_omega);
        if (!ri_made)
            return std::unexpected(ri_made.error());
        const RiResponse ri = std::move(*ri_made);
        if (spherical(in.basis))
        {
            if (auto ok = check_mo_rows(*in.basis, {&in.C_occ, &in.C_virt}); !ok)
                return std::unexpected(ok.error());
            auto density = HartreeFock::BasisFunctions::to_cartesian(*in.basis, in.density);
            if (!density)
                return std::unexpected(density.error());
            in.density = std::move(*density);
            in.C_occ = mos_to_cartesian(*in.basis, in.C_occ);
            in.C_virt = mos_to_cartesian(*in.basis, in.C_virt);
        }
        const int nocc = static_cast<int>(in.C_occ.cols());
        const int nvirt = static_cast<int>(in.C_virt.cols());
        const std::size_t nb = static_cast<std::size_t>(in.density.rows());
        const Eigen::VectorXd diag = orbital_energy_difference_diagonal(in.eps, nocc);

        // Precompute the XC second-derivative kernel once per geometry/SCF step
        // instead of re-evaluating the ground-state density and LibXC f_xc on
        // every GMRES/CPHF iteration.
        std::optional<RKSXCKernel> rks_kernel;
        std::optional<UKSXCKernel> uks_kernel;
        const bool is_meta_gga =
            in.x_functional->is_meta_gga_like() ||
            (!in.x_functional->is_combined_exchange_correlation() && in.c_functional->is_meta_gga_like());
        if (is_meta_gga)
        {
            auto x_pol = XC::Functional::create(in.x_functional->id(), XC::Spin::Polarized);
            auto c_pol = XC::Functional::create(in.c_functional->id(), XC::Spin::Polarized);
            if (!x_pol || !c_pol)
                return std::unexpected(x_pol ? c_pol.error() : x_pol.error());
            const Eigen::MatrixXd half_ground = 0.5 * in.density;
            auto k = prepare_uks_xc_kernel(
                *in.molecular_grid, in.ao_grid, half_ground, half_ground, *x_pol, *c_pol);
            if (!k)
                return std::unexpected(k.error());
            uks_kernel = std::move(*k);
        }
        else
        {
            auto k = prepare_rks_xc_kernel(
                *in.molecular_grid, in.ao_grid, in.density, *in.x_functional, *in.c_functional);
            if (!k)
                return std::unexpected(k.error());
            rks_kernel = std::move(*k);
        }

        VV10Kernel vv10_kernel = std::move(in.vv10_kernel);
        if (!vv10_kernel && in.vv10_b > 0.0 && in.vv10_molecule && in.basis)
        {
            auto vv_grid = build_vv10_response_grid(*in.vv10_molecule, *in.basis, in.vv10_pyscf_level);
            if (!vv_grid)
                return std::unexpected(vv_grid.error());
            auto vk = prepare_vv10_kernel(vv_grid->grid, vv_grid->ao, in.density,
                                          in.vv10_b, in.vv10_C, in.vv10_options);
            if (!vk)
                return std::unexpected(vk.error());
            vv10_kernel = std::move(*vk);
        }

        return std::function<Eigen::VectorXd(const Eigen::VectorXd &)>(
            [in = std::move(in), nocc, nvirt, nb, diag, Co_w, Cv_w, ri,
             rks_kernel = std::move(rks_kernel), uks_kernel = std::move(uks_kernel),
             vv10_kernel = std::move(vv10_kernel)](const Eigen::VectorXd &x) -> Eigen::VectorXd
        {
            const Eigen::MatrixXd xm = HartreeFock::RotationBlock{nocc, nvirt}.unpack(x);
            const Eigen::MatrixXd d1 = in.C_virt * xm * in.C_occ.transpose();
            const Eigen::MatrixXd dp = d1 + d1.transpose();
            std::expected<Eigen::MatrixXd, std::string> dvxc;
            if (uks_kernel)
            {
                const Eigen::MatrixXd half_dp = 0.5 * dp;
                auto res = uks_kernel->apply(half_dp, half_dp);
                dvxc = res ? std::expected<Eigen::MatrixXd, std::string>(std::move(res->first))
                           : std::unexpected(res.error());
            }
            else
            {
                dvxc = rks_kernel->apply(dp);
            }
            if (!dvxc)
                return Eigen::VectorXd::Zero(x.size());
            if (vv10_kernel)
            {
                auto dvv = vv10_kernel.apply(dp);
                if (!dvv)
                    return Eigen::VectorXd::Zero(x.size());
                dvxc->noalias() += *dvv;
            }
            if (in.ri)
            {
                const Eigen::MatrixXd d1w = Cv_w * xm * Co_w.transpose();
                const Eigen::MatrixXd dpw = d1w + d1w.transpose();
                Eigen::MatrixXd djk = ri.J(dpw);
                if (!ri.exchange.empty())
                    djk.noalias() -= 0.5 * ri.K(dpw);
                return diag.cwiseProduct(x) + in.kernel_scale * (
                    pack_hessian_vector_product_cphf_order(djk, Co_w, Cv_w) +
                    pack_hessian_vector_product_cphf_order(*dvxc, in.C_occ, in.C_virt));
            }
            Eigen::MatrixXd djk;
            if (in.full_range_exchange_coefficient != 0.0)
            {
                const HartreeFock::Integrals::FockChannel channel{
                    &dp, 1.0, &dp, -0.5 * in.full_range_exchange_coefficient};
                djk = std::move(_compute_2e_fock_batch(
                    *in.shell_pairs,
                    std::span<const HartreeFock::Integrals::FockChannel>(&channel, 1),
                    nb, in.engine, HartreeFock::ERIKernel::Coulomb,
                    0.0, in.tol_eri, in.sym_ops)[0]);
            }
            else
            {
                djk = _compute_2e_j_direct(
                    *in.shell_pairs, dp, nb, in.engine, HartreeFock::ERIKernel::Coulomb,
                    0.0, in.tol_eri, in.sym_ops);
            }
            if (in.short_range_exchange_coefficient != 0.0)
                djk.noalias() -= 0.5 * in.short_range_exchange_coefficient * _compute_2e_k_direct(
                    *in.shell_pairs, dp, nb, in.engine, HartreeFock::ERIKernel::ShortRange,
                    in.range_separation_omega, in.tol_eri, in.sym_ops);
            djk.noalias() += *dvxc;
            return diag.cwiseProduct(x) + in.kernel_scale *
                pack_hessian_vector_product_cphf_order(djk, in.C_occ, in.C_virt);
        });
    }

    // (A + B) and (A − B) of the spin-conserving UKS response, on packed
    // [alpha | beta] rotations, in one integral pass per kernel.
    //   (A + B): G_σ = J[dPa + dPb] − c_fr K[dPσ] − c_sr K_SR[dPσ] plus the XC
    //   kernel, dPσ the symmetric rotation density (UKS convention, no RKS 2x
    //   on the kernel; docs/SOSCF_DFT.md invariant 2).
    //   (A − B): the orbital gaps minus (c_fr K + c_sr K_SR) of the
    //   antisymmetric density Dσ = M − Mᵀ, M = C_v x C_oᵀ, per spin. Coulomb
    //   and the XC kernel act on the density, which an antisymmetric D does
    //   not have, so they cancel; a pure functional's (A − B) is the diagonal
    //   (docs/IR_RAMAN_SPECTRA.md step 6).
    // The XC kernel is prepared once (the ground densities are fixed).
    std::expected<UksSpinPairOp, std::string>
    build_uks_orbital_hessian_spin_pair_op(const UksOrbitalHessianInputs &in_working)
    {
        UksOrbitalHessianInputs in = in_working;
        const Eigen::MatrixXd Cao_w = in.Ca_occ, Cav_w = in.Ca_virt, Cbo_w = in.Cb_occ, Cbv_w = in.Cb_virt;
        auto ri_made = RiResponse::make(in.ri, in.full_range_exchange_coefficient,
                                        in.short_range_exchange_coefficient, in.range_separation_omega);
        if (!ri_made)
            return std::unexpected(ri_made.error());
        const RiResponse ri = std::move(*ri_made);
        if (spherical(in.basis))
        {
            if (auto ok = check_mo_rows(*in.basis, {&in.Ca_occ, &in.Ca_virt, &in.Cb_occ, &in.Cb_virt}); !ok)
                return std::unexpected(ok.error());
            auto pa = HartreeFock::BasisFunctions::to_cartesian(*in.basis, in.alpha_density);
            auto pb = HartreeFock::BasisFunctions::to_cartesian(*in.basis, in.beta_density);
            if (!pa || !pb)
                return std::unexpected(pa ? pb.error() : pa.error());
            in.alpha_density = std::move(*pa);
            in.beta_density = std::move(*pb);
            for (Eigen::MatrixXd *C : {&in.Ca_occ, &in.Ca_virt, &in.Cb_occ, &in.Cb_virt})
                *C = mos_to_cartesian(*in.basis, *C);
        }
        auto kernel = prepare_uks_xc_kernel(*in.molecular_grid, in.ao_grid, in.alpha_density, in.beta_density,
                                            *in.x_functional, *in.c_functional);
        if (!kernel)
            return std::unexpected(kernel.error());
        VV10Kernel vv10_kernel = std::move(in.vv10_kernel);
        if (!vv10_kernel && in.vv10_b > 0.0 && in.vv10_molecule && in.basis)
        {
            auto vv_grid = build_vv10_response_grid(*in.vv10_molecule, *in.basis, in.vv10_pyscf_level);
            if (!vv_grid)
                return std::unexpected(vv_grid.error());
            auto vk = prepare_vv10_kernel(vv_grid->grid, vv_grid->ao,
                                          in.alpha_density + in.beta_density,
                                          in.vv10_b, in.vv10_C, in.vv10_options);
            if (!vk)
                return std::unexpected(vk.error());
            vv10_kernel = std::move(*vk);
        }
        const int na = static_cast<int>(in.Ca_occ.cols()), nva = static_cast<int>(in.Ca_virt.cols());
        const int nb_occ = static_cast<int>(in.Cb_occ.cols()), nvb = static_cast<int>(in.Cb_virt.cols());
        const int nova = nva * na, novb = nvb * nb_occ;
        const std::size_t nb = static_cast<std::size_t>(in.alpha_density.rows());
        const Eigen::VectorXd diag_a = orbital_energy_difference_diagonal(in.eps_a, na);
        const Eigen::VectorXd diag_b = orbital_energy_difference_diagonal(in.eps_b, nb_occ);
        return UksSpinPairOp(
            [in = std::move(in), kernel = std::move(*kernel), vv10_kernel = std::move(vv10_kernel),
             na, nva, nb_occ, nvb, nova, novb, nb, diag_a,
             diag_b, Cao_w, Cav_w, Cbo_w, Cbv_w, ri](const Eigen::MatrixXd &Xp, const Eigen::MatrixXd &Xm,
                                                      double beta_sign)
                -> std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
        {
            using HartreeFock::Integrals::FockChannel;
            const Eigen::Index kp = Xp.cols(), km = Xm.cols();
            // Tied spins: only alpha is built and returned.
            const bool tied = beta_sign != 0.0;
            const bool coulomb_acts = beta_sign != -1.0; // the triplet's total density is zero
            const std::size_t nspin = tied ? 1 : 2;
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const auto failed = [&]
            {
                return std::pair{Eigen::MatrixXd::Constant(Xp.rows(), kp, nan).eval(),
                                 Eigen::MatrixXd::Constant(Xm.rows(), km, nan).eval()};
            };
            const auto unpack = [](const Eigen::MatrixXd &X, Eigen::Index c, int offset, int nocc, int nvirt)
            {
                return HartreeFock::RotationBlock{nocc, nvirt, offset}.unpack(X.col(c));
            };
            // sign +1: the symmetric density of (A + B); −1: the
            // antisymmetric one of (A − B).
            const auto density = [](const Eigen::MatrixXd &xm, const Eigen::MatrixXd &Co, const Eigen::MatrixXd &Cv,
                                    double sign)
            {
                const Eigen::MatrixXd M = Cv * xm * Co.transpose();
                return Eigen::MatrixXd(M + sign * M.transpose());
            };
            // (a, i) orientation: K of an antisymmetric density is
            // antisymmetric, so the (i, a) pack of the (A + B) code would
            // flip its sign. Packed a-major, as everywhere.
            const auto pack_ai = [](const Eigen::MatrixXd &V, const Eigen::MatrixXd &C_o, const Eigen::MatrixXd &C_v)
            {
                const Eigen::MatrixXd v = C_v.transpose() * V * C_o; // n_virt x n_occ
                Eigen::VectorXd packed(v.size());
                for (Eigen::Index a = 0; a < v.rows(); ++a)
                    for (Eigen::Index i = 0; i < v.cols(); ++i)
                        packed(a * v.cols() + i) = v(a, i);
                return packed;
            };

            std::vector<Eigen::MatrixXd> xa(kp), xb(kp), dPa(kp), dPb(kp);
            for (Eigen::Index c = 0; c < kp; ++c)
            {
                xa[c] = unpack(Xp, c, 0, na, nva);
                dPa[c] = density(xa[c], in.Ca_occ, in.Ca_virt, 1.0);
                if (tied)
                {
                    dPb[c] = beta_sign * dPa[c];
                    continue;
                }
                xb[c] = unpack(Xp, c, nova, nb_occ, nvb);
                dPb[c] = density(xb[c], in.Cb_occ, in.Cb_virt, 1.0);
            }
            const Eigen::Index rows = tied ? nova : nova + novb;
            Eigen::MatrixXd Yp(rows, kp), Ym(rows, km);
            for (Eigen::Index c = 0; c < km; ++c)
            {
                Ym.col(c).head(nova) = diag_a.cwiseProduct(Xm.col(c).head(nova));
                if (!tied)
                    Ym.col(c).tail(novb) = diag_b.cwiseProduct(Xm.col(c).tail(novb));
            }
            // The XC kernel for every (A + B) column in one grid pass.
            std::vector<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>> dV;
            if (kp > 0)
            {
                auto v = kernel.apply_batch(dPa, dPb);
                if (!v)
                    return failed();
                dV = std::move(*v);
                if (coulomb_acts && vv10_kernel)
                {
                    std::vector<Eigen::MatrixXd> dPt_vv(static_cast<std::size_t>(kp));
                    for (Eigen::Index c = 0; c < kp; ++c)
                        dPt_vv[static_cast<std::size_t>(c)] = dPa[static_cast<std::size_t>(c)] + dPb[static_cast<std::size_t>(c)];
                    auto vv = vv10_kernel.apply_batch(dPt_vv);
                    if (!vv)
                        return failed();
                    for (Eigen::Index c = 0; c < kp; ++c)
                    {
                        dV[static_cast<std::size_t>(c)].first.noalias() += (*vv)[static_cast<std::size_t>(c)];
                        dV[static_cast<std::size_t>(c)].second.noalias() += (*vv)[static_cast<std::size_t>(c)];
                    }
                }
            }
            const double c_fr = in.full_range_exchange_coefficient, c_sr = in.short_range_exchange_coefficient;
            const bool exchange = c_fr != 0.0 || c_sr != 0.0;

            if (in.ri)
            {
                for (Eigen::Index c = 0; c < kp; ++c)
                {
                    const Eigen::MatrixXd dPa_w = density(xa[c], Cao_w, Cav_w, 1.0);
                    const Eigen::MatrixXd dPb_w = tied ? Eigen::MatrixXd(beta_sign * dPa_w)
                                                       : density(xb[c], Cbo_w, Cbv_w, 1.0);
                    Eigen::MatrixXd Ga = coulomb_acts ? ri.J(dPa_w + dPb_w)
                                                      : Eigen::MatrixXd::Zero(dPa_w.rows(), dPa_w.cols()).eval();
                    Eigen::MatrixXd Gb = Ga;
                    if (!ri.exchange.empty())
                        Ga.noalias() -= ri.K(dPa_w);
                    Yp.col(c).head(nova) = diag_a.cwiseProduct(Xp.col(c).head(nova)) +
                                           pack_hessian_vector_product_cphf_order(Ga, Cao_w, Cav_w) +
                                           pack_hessian_vector_product_cphf_order(dV[c].first, in.Ca_occ, in.Ca_virt);
                    if (tied)
                        continue;
                    if (!ri.exchange.empty())
                        Gb.noalias() -= ri.K(dPb_w);
                    Yp.col(c).tail(novb) = diag_b.cwiseProduct(Xp.col(c).tail(novb)) +
                                           pack_hessian_vector_product_cphf_order(Gb, Cbo_w, Cbv_w) +
                                           pack_hessian_vector_product_cphf_order(dV[c].second, in.Cb_occ, in.Cb_virt);
                }
                if (exchange)
                    for (Eigen::Index c = 0; c < km; ++c)
                    {
                        Ym.col(c).head(nova) -= pack_ai(
                            ri.K(density(unpack(Xm, c, 0, na, nva), Cao_w, Cav_w, -1.0)), Cao_w, Cav_w);
                        if (tied)
                            continue;
                        Ym.col(c).tail(novb) -= pack_ai(
                            ri.K(density(unpack(Xm, c, nova, nb_occ, nvb), Cbo_w, Cbv_w, -1.0)), Cbo_w, Cbv_w);
                    }
                return {std::move(Yp), std::move(Ym)};
            }

            // Channels: per (A + B) column and spin {dPt, 1, dPσ, −c_fr}; per
            // (A − B) column and spin {−, −, Dσ, c_fr}. J and every full-range
            // K in one Coulomb pass, every short-range K in one more.
            std::vector<Eigen::MatrixXd> dPt(kp), Dm;
            for (Eigen::Index c = 0; c < kp; ++c)
                dPt[c] = dPa[c] + dPb[c];
            if (exchange)
            {
                Dm.reserve(static_cast<std::size_t>(2 * km)); // stable addresses
                for (Eigen::Index c = 0; c < km; ++c)
                {
                    Dm.push_back(density(unpack(Xm, c, 0, na, nva), in.Ca_occ, in.Ca_virt, -1.0));
                    if (!tied)
                        Dm.push_back(density(unpack(Xm, c, nova, nb_occ, nvb), in.Cb_occ, in.Cb_virt, -1.0));
                }
            }
            const auto channels = [&](double coef, bool coulomb)
            {
                std::vector<FockChannel> ch;
                for (Eigen::Index c = 0; c < kp; ++c)
                {
                    ch.push_back({coulomb ? &dPt[c] : nullptr, coulomb ? 1.0 : 0.0,
                                  coef != 0.0 ? &dPa[c] : nullptr, -coef});
                    if (!tied)
                        ch.push_back({coulomb ? &dPt[c] : nullptr, coulomb ? 1.0 : 0.0,
                                      coef != 0.0 ? &dPb[c] : nullptr, -coef});
                }
                if (coef != 0.0)
                    for (const auto &M : Dm)
                        ch.push_back({nullptr, 0.0, &M, coef});
                return ch;
            };
            const std::size_t m0 = nspin * static_cast<std::size_t>(kp);
            std::vector<Eigen::MatrixXd> G(m0 + Dm.size(),
                                           Eigen::MatrixXd::Zero(nb, nb));
            const auto add = [&](const std::vector<FockChannel> &ch, HartreeFock::ERIKernel kern, double omega)
            {
                if (ch.empty())
                    return;
                const auto part =
                    _compute_2e_fock_batch(*in.shell_pairs, ch, nb, in.engine, kern, omega, in.tol_eri, in.sym_ops);
                // A pass without exchange omits the (A − B) channels, the tail.
                for (std::size_t i = 0; i < part.size(); ++i)
                    G[i] += part[i];
            };
            // The Coulomb pass runs whenever there is a (A + B) column with a
            // Coulomb term or a full-range exchange term.
            if ((kp > 0 && coulomb_acts) || c_fr != 0.0)
                add(channels(c_fr, coulomb_acts), HartreeFock::ERIKernel::Coulomb, 0.0);
            if (c_sr != 0.0)
                add(channels(c_sr, false), HartreeFock::ERIKernel::ShortRange, in.range_separation_omega);
            for (Eigen::Index c = 0; c < kp; ++c)
            {
                Yp.col(c).head(nova) =
                    diag_a.cwiseProduct(Xp.col(c).head(nova)) +
                    pack_hessian_vector_product_cphf_order(G[nspin * c] + dV[c].first, in.Ca_occ, in.Ca_virt);
                if (tied)
                    continue;
                Yp.col(c).tail(novb) =
                    diag_b.cwiseProduct(Xp.col(c).tail(novb)) +
                    pack_hessian_vector_product_cphf_order(G[2 * c + 1] + dV[c].second, in.Cb_occ, in.Cb_virt);
            }
            for (Eigen::Index c = 0; c < km && exchange; ++c)
            {
                Ym.col(c).head(nova) -= pack_ai(G[m0 + nspin * c], in.Ca_occ, in.Ca_virt);
                if (tied)
                    continue;
                Ym.col(c).tail(novb) -= pack_ai(G[m0 + 2 * c + 1], in.Cb_occ, in.Cb_virt);
            }
            return {std::move(Yp), std::move(Ym)};
        });
    }

    std::expected<UksPairOp, std::string>
    build_uks_orbital_hessian_pair_op(const UksOrbitalHessianInputs &in)
    {
        auto op = build_uks_orbital_hessian_spin_pair_op(in);
        if (!op)
            return std::unexpected(op.error());
        return UksPairOp([op = std::move(*op)](const Eigen::MatrixXd &Xp, const Eigen::MatrixXd &Xm)
                         { return op(Xp, Xm, 0.0); });
    }

    std::expected<UksBatchOp, std::string>
    build_uks_orbital_hessian_batch_op(const UksOrbitalHessianInputs &in)
    {
        auto pair = build_uks_orbital_hessian_pair_op(in);
        if (!pair)
            return std::unexpected(pair.error());
        return UksBatchOp([pair = std::move(*pair)](const Eigen::MatrixXd &X)
                          { return pair(X, Eigen::MatrixXd(X.rows(), 0)).first; });
    }

    namespace
    {
        std::expected<std::function<Eigen::VectorXd(const Eigen::VectorXd &)>, std::string>
        single_column(std::expected<UksBatchOp, std::string> op)
        {
            if (!op)
                return std::unexpected(op.error());
            return std::function<Eigen::VectorXd(const Eigen::VectorXd &)>(
                [op = std::move(*op)](const Eigen::VectorXd &x) -> Eigen::VectorXd
                { return op(Eigen::MatrixXd(x)).col(0); });
        }
    } // namespace

    std::expected<std::function<Eigen::VectorXd(const Eigen::VectorXd &)>, std::string>
    build_uks_orbital_hessian_op(const UksOrbitalHessianInputs &in)
    {
        return single_column(build_uks_orbital_hessian_batch_op(in));
    }

}
