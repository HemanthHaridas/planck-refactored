#include "ks_orbital_hessian.h"
#include <limits>
#include <memory>
#include <vector>
#include "analytic_hessian.h"
#include "response_packing.h"
#include "integrals/base.h"
#include "basis/spherical.h"
#include "post_hf/ri/ri_eri.h"

namespace DFT::Driver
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
        return std::function<Eigen::VectorXd(const Eigen::VectorXd &)>(
            [in = std::move(in), nocc, nvirt, nb, diag, Co_w, Cv_w, ri](const Eigen::VectorXd &x) -> Eigen::VectorXd
        {
            Eigen::MatrixXd xm(nvirt, nocc);
            for (int a = 0; a < nvirt; ++a)
                for (int i = 0; i < nocc; ++i)
                    xm(a, i) = x(a * nocc + i);
            const Eigen::MatrixXd d1 = in.C_virt * xm * in.C_occ.transpose();
            const Eigen::MatrixXd dp = d1 + d1.transpose();
            const auto dvxc = compute_analytic_xc_hessian_vector_product(
                *in.molecular_grid, *in.ao_grid, in.density, dp,
                *in.x_functional, *in.c_functional);
            if (!dvxc)
                return Eigen::VectorXd::Zero(x.size());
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
            const Eigen::MatrixXd dj = _compute_2e_j_direct(
                *in.shell_pairs, dp, nb, in.engine, HartreeFock::ERIKernel::Coulomb,
                0.0, in.tol_eri, in.sym_ops);
            Eigen::MatrixXd dk = Eigen::MatrixXd::Zero(dj.rows(), dj.cols());
            if (in.full_range_exchange_coefficient != 0.0)
                dk.noalias() += in.full_range_exchange_coefficient * _compute_2e_k_direct(
                    *in.shell_pairs, dp, nb, in.engine, HartreeFock::ERIKernel::Coulomb,
                    0.0, in.tol_eri, in.sym_ops);
            if (in.short_range_exchange_coefficient != 0.0)
                dk.noalias() += in.short_range_exchange_coefficient * _compute_2e_k_direct(
                    *in.shell_pairs, dp, nb, in.engine, HartreeFock::ERIKernel::ShortRange,
                    in.range_separation_omega, in.tol_eri, in.sym_ops);
            return diag.cwiseProduct(x) + in.kernel_scale * (
                pack_hessian_vector_product_cphf_order(dj, in.C_occ, in.C_virt) +
                pack_hessian_vector_product_cphf_order(*dvxc, in.C_occ, in.C_virt) +
                pack_hessian_vector_product_cphf_order(-0.5 * dk, in.C_occ, in.C_virt));
        });
    }

    std::expected<UksBatchOp, std::string>
    build_uks_orbital_hessian_batch_op(const UksOrbitalHessianInputs &in_working)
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
        auto kernel = prepare_uks_xc_kernel(*in.molecular_grid, *in.ao_grid, in.alpha_density, in.beta_density,
                                            *in.x_functional, *in.c_functional);
        if (!kernel)
            return std::unexpected(kernel.error());
        const int na = static_cast<int>(in.Ca_occ.cols()), nva = static_cast<int>(in.Ca_virt.cols());
        const int nb_occ = static_cast<int>(in.Cb_occ.cols()), nvb = static_cast<int>(in.Cb_virt.cols());
        const int nova = nva * na, novb = nvb * nb_occ;
        const std::size_t nb = static_cast<std::size_t>(in.alpha_density.rows());
        const Eigen::VectorXd diag_a = orbital_energy_difference_diagonal(in.eps_a, na);
        const Eigen::VectorXd diag_b = orbital_energy_difference_diagonal(in.eps_b, nb_occ);
        return UksBatchOp(
            [in = std::move(in), kernel = std::move(*kernel), na, nva, nb_occ, nvb, nova, novb, nb, diag_a,
             diag_b, Cao_w, Cav_w, Cbo_w, Cbv_w, ri](const Eigen::MatrixXd &X) -> Eigen::MatrixXd
        {
            using HartreeFock::Integrals::FockChannel;
            const Eigen::Index k = X.cols();
            const Eigen::MatrixXd nan =
                Eigen::MatrixXd::Constant(X.rows(), k, std::numeric_limits<double>::quiet_NaN());
            // Rotations as matrices, per column.
            std::vector<Eigen::MatrixXd> xa(k), xb(k), dPa(k), dPb(k);
            for (Eigen::Index c = 0; c < k; ++c)
            {
                xa[c].resize(nva, na);
                xb[c].resize(nvb, nb_occ);
                for (int a = 0; a < nva; ++a)
                    for (int i = 0; i < na; ++i)
                        xa[c](a, i) = X(a * na + i, c);
                for (int a = 0; a < nvb; ++a)
                    for (int i = 0; i < nb_occ; ++i)
                        xb[c](a, i) = X(nova + a * nb_occ + i, c);
                const Eigen::MatrixXd d1a = in.Ca_virt * xa[c] * in.Ca_occ.transpose();
                const Eigen::MatrixXd d1b = in.Cb_virt * xb[c] * in.Cb_occ.transpose();
                dPa[c] = d1a + d1a.transpose();
                dPb[c] = d1b + d1b.transpose();
            }
            // The XC kernel for every column in one grid pass.
            const auto dV = kernel.apply_batch(dPa, dPb);
            if (!dV)
                return nan;

            Eigen::MatrixXd Y(nova + novb, k);
            if (in.ri)
            {
                for (Eigen::Index c = 0; c < k; ++c)
                {
                    const Eigen::MatrixXd ea = Cav_w * xa[c] * Cao_w.transpose();
                    const Eigen::MatrixXd eb = Cbv_w * xb[c] * Cbo_w.transpose();
                    const Eigen::MatrixXd dPa_w = ea + ea.transpose(), dPb_w = eb + eb.transpose();
                    Eigen::MatrixXd Ga = ri.J(dPa_w + dPb_w);
                    Eigen::MatrixXd Gb = Ga;
                    if (!ri.exchange.empty())
                    {
                        Ga.noalias() -= ri.K(dPa_w);
                        Gb.noalias() -= ri.K(dPb_w);
                    }
                    Y.col(c).head(nova) = diag_a.cwiseProduct(X.col(c).head(nova)) +
                                          pack_hessian_vector_product_cphf_order(Ga, Cao_w, Cav_w) +
                                          pack_hessian_vector_product_cphf_order((*dV)[c].first, in.Ca_occ, in.Ca_virt);
                    Y.col(c).tail(novb) = diag_b.cwiseProduct(X.col(c).tail(novb)) +
                                          pack_hessian_vector_product_cphf_order(Gb, Cbo_w, Cbv_w) +
                                          pack_hessian_vector_product_cphf_order((*dV)[c].second, in.Cb_occ, in.Cb_virt);
                }
                return Y;
            }

            // Per column and spin, G_σ = J[dPa + dPb] − c_fr K[dPσ] − c_sr K_SR[dPσ]
            // (UKS convention, no RKS 2x on the kernel; docs/SOSCF_DFT.md
            // invariant 2): J and the full-range K of every column in one
            // Coulomb pass, the short-range K in one more.
            const double c_fr = in.full_range_exchange_coefficient, c_sr = in.short_range_exchange_coefficient;
            std::vector<Eigen::MatrixXd> dPt(k);
            std::vector<FockChannel> ch;
            for (Eigen::Index c = 0; c < k; ++c)
            {
                dPt[c] = dPa[c] + dPb[c];
                ch.push_back({&dPt[c], 1.0, c_fr != 0.0 ? &dPa[c] : nullptr, -c_fr});
                ch.push_back({&dPt[c], 1.0, c_fr != 0.0 ? &dPb[c] : nullptr, -c_fr});
            }
            std::vector<Eigen::MatrixXd> G = _compute_2e_fock_batch(
                *in.shell_pairs, ch, nb, in.engine, HartreeFock::ERIKernel::Coulomb, 0.0, in.tol_eri, in.sym_ops);
            if (c_sr != 0.0)
            {
                std::vector<FockChannel> sr;
                for (Eigen::Index c = 0; c < k; ++c)
                {
                    sr.push_back({nullptr, 0.0, &dPa[c], -c_sr});
                    sr.push_back({nullptr, 0.0, &dPb[c], -c_sr});
                }
                const auto Gsr = _compute_2e_fock_batch(*in.shell_pairs, sr, nb, in.engine,
                                                        HartreeFock::ERIKernel::ShortRange,
                                                        in.range_separation_omega, in.tol_eri, in.sym_ops);
                for (std::size_t i = 0; i < G.size(); ++i)
                    G[i] += Gsr[i];
            }
            for (Eigen::Index c = 0; c < k; ++c)
            {
                Y.col(c).head(nova) =
                    diag_a.cwiseProduct(X.col(c).head(nova)) +
                    pack_hessian_vector_product_cphf_order(G[2 * c] + (*dV)[c].first, in.Ca_occ, in.Ca_virt);
                Y.col(c).tail(novb) =
                    diag_b.cwiseProduct(X.col(c).tail(novb)) +
                    pack_hessian_vector_product_cphf_order(G[2 * c + 1] + (*dV)[c].second, in.Cb_occ, in.Cb_virt);
            }
            return Y;
        });
    }

    std::expected<UksBatchOp, std::string>
    build_uks_orbital_hessian_minus_batch_op(const UksOrbitalHessianInputs &in_working)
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
            for (Eigen::MatrixXd *C : {&in.Ca_occ, &in.Ca_virt, &in.Cb_occ, &in.Cb_virt})
                *C = mos_to_cartesian(*in.basis, *C);
        }
        const int na = static_cast<int>(in.Ca_occ.cols()), nva = static_cast<int>(in.Ca_virt.cols());
        const int nb_occ = static_cast<int>(in.Cb_occ.cols()), nvb = static_cast<int>(in.Cb_virt.cols());
        const int nova = nva * na, novb = nvb * nb_occ;
        const std::size_t nb = static_cast<std::size_t>(in.Ca_occ.rows());
        const Eigen::VectorXd diag_a = orbital_energy_difference_diagonal(in.eps_a, na);
        const Eigen::VectorXd diag_b = orbital_energy_difference_diagonal(in.eps_b, nb_occ);
        const bool exchange = in.full_range_exchange_coefficient != 0.0 || in.short_range_exchange_coefficient != 0.0;
        // (A − B): the orbital gaps minus the exact exchange of the
        // antisymmetric density D = M − Mᵀ, M = C_v x C_oᵀ, per spin (UKS
        // convention, no RKS 2x; the KS (A + B) above has the same per-spin
        // -K). Coulomb and the XC kernel act on the density, which an
        // antisymmetric D does not have, so they cancel; a pure functional's
        // (A − B) is the diagonal (docs/IR_RAMAN_SPECTRA.md step 6).
        return UksBatchOp(
            [in = std::move(in), na, nva, nb_occ, nvb, nova, novb, nb, diag_a, diag_b, exchange, Cao_w, Cav_w, Cbo_w,
             Cbv_w, ri](const Eigen::MatrixXd &X) -> Eigen::MatrixXd
        {
            using HartreeFock::Integrals::FockChannel;
            const Eigen::Index k = X.cols();
            Eigen::MatrixXd Y(nova + novb, k);
            for (Eigen::Index c = 0; c < k; ++c)
            {
                Y.col(c).head(nova) = diag_a.cwiseProduct(X.col(c).head(nova));
                Y.col(c).tail(novb) = diag_b.cwiseProduct(X.col(c).tail(novb));
            }
            if (!exchange)
                return Y;
            const auto unpack = [&](Eigen::Index c, int offset, int nocc, int nvirt)
            {
                Eigen::MatrixXd xm(nvirt, nocc);
                for (int a = 0; a < nvirt; ++a)
                    for (int i = 0; i < nocc; ++i)
                        xm(a, i) = X(offset + a * nocc + i, c);
                return xm;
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
            const auto anti = [](const Eigen::MatrixXd &xm, const Eigen::MatrixXd &Co, const Eigen::MatrixXd &Cv)
            {
                const Eigen::MatrixXd M = Cv * xm * Co.transpose();
                return Eigen::MatrixXd(M - M.transpose());
            };
            if (in.ri)
            {
                for (Eigen::Index c = 0; c < k; ++c)
                {
                    Y.col(c).head(nova) -= pack_ai(ri.K(anti(unpack(c, 0, na, nva), Cao_w, Cav_w)), Cao_w, Cav_w);
                    Y.col(c).tail(novb) -=
                        pack_ai(ri.K(anti(unpack(c, nova, nb_occ, nvb), Cbo_w, Cbv_w)), Cbo_w, Cbv_w);
                }
                return Y;
            }
            // Every column and spin in one pass per exchange kernel.
            std::vector<Eigen::MatrixXd> D;
            D.reserve(static_cast<std::size_t>(2 * k));
            for (Eigen::Index c = 0; c < k; ++c)
            {
                D.push_back(anti(unpack(c, 0, na, nva), in.Ca_occ, in.Ca_virt));
                D.push_back(anti(unpack(c, nova, nb_occ, nvb), in.Cb_occ, in.Cb_virt));
            }
            std::vector<Eigen::MatrixXd> K(D.size(), Eigen::MatrixXd::Zero(nb, nb));
            const auto add = [&](double coef, HartreeFock::ERIKernel kern, double omega)
            {
                if (coef == 0.0)
                    return;
                std::vector<FockChannel> ch;
                for (const auto &M : D)
                    ch.push_back({nullptr, 0.0, &M, coef});
                const auto part =
                    _compute_2e_fock_batch(*in.shell_pairs, ch, nb, in.engine, kern, omega, in.tol_eri, in.sym_ops);
                for (std::size_t i = 0; i < K.size(); ++i)
                    K[i] += part[i];
            };
            add(in.full_range_exchange_coefficient, HartreeFock::ERIKernel::Coulomb, 0.0);
            add(in.short_range_exchange_coefficient, HartreeFock::ERIKernel::ShortRange, in.range_separation_omega);
            for (Eigen::Index c = 0; c < k; ++c)
            {
                Y.col(c).head(nova) -= pack_ai(K[2 * c], in.Ca_occ, in.Ca_virt);
                Y.col(c).tail(novb) -= pack_ai(K[2 * c + 1], in.Cb_occ, in.Cb_virt);
            }
            return Y;
        });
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

    std::expected<std::function<Eigen::VectorXd(const Eigen::VectorXd &)>, std::string>
    build_uks_orbital_hessian_minus_op(const UksOrbitalHessianInputs &in)
    {
        return single_column(build_uks_orbital_hessian_minus_batch_op(in));
    }
}
