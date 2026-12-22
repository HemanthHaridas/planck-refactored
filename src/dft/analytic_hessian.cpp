#include "analytic_hessian.h"
#include "base/rotation_block.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace DFT
{
    namespace
    {
        // A combined exchange-correlation libxc entry (B3LYP, PBE0, HSE06,
        // ...) already carries its correlation in the exchange slot, so
        // summing a second fxc[correlation_functional] double-counts a
        // correlation fxc -- the same reason the KS-matrix build guards on
        // is_combined_exchange_correlation() ("configured correlation is
        // ignored"). Zero the correlation second-derivative (and, for GGA,
        // vsigma) arrays under that predicate. See
        // docs/DFT_ANALYTIC_FXC_HESSIAN.md.
        template <class... Vecs>
        void drop_correlation_if_combined(const XC::Functional &exchange_functional, Vecs &...vecs)
        {
            if (!exchange_functional.is_combined_exchange_correlation())
                return;
            (std::fill(vecs.begin(), vecs.end(), 0.0), ...);
        }
    } // namespace

    struct RKSXCKernelData
    {
        AOGridEvaluation ao;
        Eigen::VectorXd weights;
        DensityChannelOnGrid ground;
        std::vector<double> rr, rs, ss, vs;
        bool gga = false;
    };

    std::expected<RKSXCKernel,std::string> prepare_rks_xc_kernel(
        const MolecularGrid &grid, const AOGridEvaluation &ao,
        const Eigen::Ref<const Eigen::MatrixXd> &density,
        const XC::Functional &x, const XC::Functional &c)
    {
        const auto n=ao.npoints(),nb=ao.nbasis();
        if (n<0 || n>std::numeric_limits<int>::max() || nb<=0 || grid.points.rows()!=n ||
            grid.points.cols()!=4 || !grid.points.allFinite() || !ao.values.allFinite() ||
            density.rows()!=nb || density.cols()!=nb || !density.allFinite() ||
            x.spin()!=XC::Spin::Unpolarized || c.spin()!=XC::Spin::Unpolarized ||
            x.is_lda_like()!=c.is_lda_like() || x.is_gga_like()!=c.is_gga_like() ||
            (!x.is_lda_like() && !x.is_gga_like()))
            return std::unexpected("RKS XC cache: invalid grid, density, spin or functional family.");
        for (const auto *grad:{&ao.grad_x,&ao.grad_y,&ao.grad_z})
            if (grad->rows()!=n || grad->cols()!=nb || !grad->allFinite())
                return std::unexpected("RKS XC cache: invalid AO gradient dimensions or values.");
        auto ground=evaluate_density_on_grid(ao,density);
        if (!ground) return std::unexpected("RKS XC cache: "+ground.error());
        auto data=std::make_shared<RKSXCKernelData>();
        data->ao=ao; data->weights=grid.points.col(3);
        data->ground=std::move(ground->total); data->gga=x.is_gga_like();
        std::vector<double> rho(static_cast<std::size_t>(n)),sigma;
        for (Eigen::Index p=0;p<n;++p) rho[p]=data->ground.rho(p);
        std::vector<double> rr_c,rs_c,ss_c,vs_c;
        if (!data->gga)
        {
            auto a=x.evaluate_lda_fxc(rho,static_cast<int>(n),data->rr);
            if (!a) return std::unexpected(a.error());
            auto b=c.evaluate_lda_fxc(rho,static_cast<int>(n),rr_c);
            if (!b) return std::unexpected(b.error());
            drop_correlation_if_combined(x,rr_c);
        }
        else
        {
            const Eigen::VectorXd sigma_grid=data->ground.gradient_squared();
            sigma.resize(static_cast<std::size_t>(n));
            for (Eigen::Index p=0;p<n;++p) sigma[p]=sigma_grid(p);
            std::vector<double> exc,vrho;
            auto a=x.evaluate_gga_exc_vxc(rho,sigma,static_cast<int>(n),exc,vrho,data->vs);
            if (!a) return std::unexpected(a.error());
            auto b=c.evaluate_gga_exc_vxc(rho,sigma,static_cast<int>(n),exc,vrho,vs_c);
            if (!b) return std::unexpected(b.error());
            auto f=x.evaluate_gga_fxc(rho,sigma,static_cast<int>(n),data->rr,data->rs,data->ss);
            if (!f) return std::unexpected(f.error());
            auto g=c.evaluate_gga_fxc(rho,sigma,static_cast<int>(n),rr_c,rs_c,ss_c);
            if (!g) return std::unexpected(g.error());
            drop_correlation_if_combined(x,rr_c,rs_c,ss_c,vs_c);
        }
        const auto combine=[n](std::vector<double> &a,const std::vector<double> &b)
        {
            if (a.size()!=static_cast<std::size_t>(n) || b.size()!=a.size()) return false;
            for (std::size_t p=0;p<a.size();++p)
            { a[p]+=b[p]; if (!std::isfinite(a[p])) return false; }
            return true;
        };
        if (!combine(data->rr,rr_c) || (data->gga &&
            (!combine(data->rs,rs_c) || !combine(data->ss,ss_c) || !combine(data->vs,vs_c))))
            return std::unexpected("RKS XC cache: invalid functional derivative arrays.");
        return RKSXCKernel(std::move(data));
    }

    std::size_t RKSXCKernel::storage_bytes() const
    {
        if (!data_) return 0;
        const auto &d=*data_;
        return sizeof(double)*(d.ao.values.size()+d.ao.grad_x.size()+d.ao.grad_y.size()+d.ao.grad_z.size()+
            d.weights.size()+d.ground.rho.size()+d.ground.grad_x.size()+d.ground.grad_y.size()+d.ground.grad_z.size()+
            d.rr.size()+d.rs.size()+d.ss.size()+d.vs.size());
    }

    std::expected<Eigen::MatrixXd,std::string> RKSXCKernel::apply(
        const Eigen::Ref<const Eigen::MatrixXd> &density) const
    {
        if (!data_) return std::unexpected("RKS XC cache: moved-from kernel.");
        const auto &d=*data_;
        const auto &ao=d.ao;
        if (density.rows()!=ao.nbasis() || density.cols()!=ao.nbasis() || !density.allFinite())
            return std::unexpected("RKS XC cache: invalid trial density.");
        auto trial=evaluate_density_on_grid(ao,density);
        if (!trial) return std::unexpected(trial.error());
        // The XC kernel action is called repeatedly by the DH Z-vector solve.
        // Keep its temporary storage O(B*N_AO), rather than materializing a
        // grid-sized weighted AO panel, and reduce point blocks in increasing
        // grid order.  This is algebraically the scalar rank-one projection
        // below, but lets Eigen execute each panel contraction as GEMM.
        constexpr Eigen::Index kPointBlock = 128;
        const Eigen::Index npoints=ao.npoints();
        const Eigen::Index nbasis=ao.nbasis();
        Eigen::MatrixXd out=Eigen::MatrixXd::Zero(nbasis,nbasis);
        for (Eigen::Index first=0;first<npoints;first+=kPointBlock)
        {
            const Eigen::Index count=std::min(kPointBlock,npoints-first);
            const auto phi=ao.values.middleRows(first,count);
            Eigen::VectorXd coefficient=Eigen::VectorXd::Zero(count);
            if (!d.gga)
            {
                for (Eigen::Index local=0;local<count;++local)
                {
                    const Eigen::Index p=first+local;
                    coefficient(local)=d.weights(p)*d.rr[static_cast<std::size_t>(p)]*
                        trial->total.rho(p);
                }
                const Eigen::MatrixXd weighted_phi=phi.array().colwise()*coefficient.array();
                out.noalias()+=phi.transpose()*weighted_phi;
                continue;
            }
            Eigen::VectorXd term_x(count),term_y(count),term_z(count);
            for (Eigen::Index local=0;local<count;++local)
            {
                const Eigen::Index p=first+local;
                const std::size_t index=static_cast<std::size_t>(p);
                const double drho=trial->total.rho(p);
                const double dot=d.ground.grad_x(p)*trial->total.grad_x(p)+
                    d.ground.grad_y(p)*trial->total.grad_y(p)+d.ground.grad_z(p)*trial->total.grad_z(p);
                const double delta_vrho=d.rr[index]*drho+2.0*d.rs[index]*dot;
                const double delta_vsigma=d.rs[index]*drho+2.0*d.ss[index]*dot;
                coefficient(local)=d.weights(p)*delta_vrho;
                term_x(local)=d.weights(p)*(2.0*delta_vsigma*d.ground.grad_x(p)+
                    2.0*d.vs[index]*trial->total.grad_x(p));
                term_y(local)=d.weights(p)*(2.0*delta_vsigma*d.ground.grad_y(p)+
                    2.0*d.vs[index]*trial->total.grad_y(p));
                term_z(local)=d.weights(p)*(2.0*delta_vsigma*d.ground.grad_z(p)+
                    2.0*d.vs[index]*trial->total.grad_z(p));
            }
            const Eigen::MatrixXd weighted_phi=phi.array().colwise()*coefficient.array();
            out.noalias()+=phi.transpose()*weighted_phi;
            const Eigen::MatrixXd projected=
                ao.grad_x.middleRows(first,count).array().colwise()*term_x.array()+
                ao.grad_y.middleRows(first,count).array().colwise()*term_y.array()+
                ao.grad_z.middleRows(first,count).array().colwise()*term_z.array();
            out.noalias()+=phi.transpose()*projected+projected.transpose()*phi;
        }
        if (!out.allFinite()) return std::unexpected("RKS XC cache: nonfinite action.");
        return out;
    }

    std::expected<Eigen::MatrixXd, std::string> compute_analytic_xc_hessian_vector_product(
        const MolecularGrid &molecular_grid,
        const AOGridEvaluation &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_density,
        const Eigen::Ref<const Eigen::MatrixXd> &trial_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional)
    {
        // Meta-GGA (docs/META_GGA_SCOPE.md step 3): the one meta-GGA kernel is
        // the polarized one. At the closed-shell point (P/2 per spin, trial
        // dP/2 per spin) its alpha response is the restricted delta V_xc.
        if (exchange_functional.is_meta_gga_like() ||
            (!exchange_functional.is_combined_exchange_correlation() && correlation_functional.is_meta_gga_like()))
        {
            auto x_pol = XC::Functional::create(exchange_functional.id(), XC::Spin::Polarized);
            auto c_pol = XC::Functional::create(correlation_functional.id(), XC::Spin::Polarized);
            if (!x_pol || !c_pol)
                return std::unexpected("compute_analytic_xc_hessian_vector_product: " +
                                       (x_pol ? c_pol.error() : x_pol.error()));
            const Eigen::MatrixXd half_ground = 0.5 * ground_density;
            auto kernel = prepare_uks_xc_kernel(molecular_grid, ao_grid, half_ground, half_ground, *x_pol, *c_pol);
            if (!kernel)
                return std::unexpected("compute_analytic_xc_hessian_vector_product: " + kernel.error());
            const Eigen::MatrixXd half_trial = 0.5 * trial_density;
            auto response = kernel->apply(half_trial, half_trial);
            if (!response)
                return std::unexpected("compute_analytic_xc_hessian_vector_product: " + response.error());
            return std::move(response->first);
        }
        if (exchange_functional.is_lda_like() != correlation_functional.is_lda_like() ||
            exchange_functional.is_gga_like() != correlation_functional.is_gga_like())
            return std::unexpected(
                "compute_analytic_xc_hessian_vector_product: exchange and correlation "
                "functionals must be the same family (both LDA-like or both GGA-like)");

        auto ground = evaluate_density_on_grid(ao_grid, ground_density);
        if (!ground)
            return std::unexpected("compute_analytic_xc_hessian_vector_product: " + ground.error());
        auto trial = evaluate_density_on_grid(ao_grid, trial_density);
        if (!trial)
            return std::unexpected("compute_analytic_xc_hessian_vector_product: " + trial.error());

        const Eigen::Index npoints = ao_grid.npoints();
        const Eigen::Index nbasis = ao_grid.nbasis();
        std::vector<double> rho_vec(static_cast<std::size_t>(npoints));
        for (Eigen::Index p = 0; p < npoints; ++p)
            rho_vec[static_cast<std::size_t>(p)] = ground->total.rho(p);

        Eigen::MatrixXd delta_v_xc_ao = Eigen::MatrixXd::Zero(nbasis, nbasis);

        if (exchange_functional.is_lda_like())
        {
            // F3.1's own verified formula: delta_V_xc = v2rho2*drho, projected
            // the same rank-1 way assemble_xc_matrix's LDA-only term is.
            std::vector<double> v2rho2_x, v2rho2_c;
            auto fxc_x = exchange_functional.evaluate_lda_fxc(rho_vec, static_cast<int>(npoints), v2rho2_x);
            if (!fxc_x)
                return std::unexpected("compute_analytic_xc_hessian_vector_product: " + fxc_x.error());
            auto fxc_c = correlation_functional.evaluate_lda_fxc(rho_vec, static_cast<int>(npoints), v2rho2_c);
            if (!fxc_c)
                return std::unexpected("compute_analytic_xc_hessian_vector_product: " + fxc_c.error());
            drop_correlation_if_combined(exchange_functional, v2rho2_c);

            for (Eigen::Index p = 0; p < npoints; ++p)
            {
                const double weight = molecular_grid.points(p, 3);
                if (weight == 0.0)
                    continue;
                const std::size_t pi = static_cast<std::size_t>(p);
                const double v2rho2_total = v2rho2_x[pi] + v2rho2_c[pi];
                const double delta_vrho = v2rho2_total * trial->total.rho(p);
                const auto phi = ao_grid.values.row(p).transpose();
                delta_v_xc_ao.noalias() += (weight * delta_vrho) * (phi * phi.transpose());
            }
            return delta_v_xc_ao;
        }

        if (!exchange_functional.is_gga_like())
            return std::unexpected(
                "compute_analytic_xc_hessian_vector_product: functional is neither LDA-like nor GGA-like");

        // GGA path: F3.3.3's own verified T1+T2+T3 decomposition, ported
        // verbatim from the (now-deleted) F3.3.4 whole-molecule probe that
        // first proved this composes correctly with real AO-projection
        // machinery -- see docs/DFT_ANALYTIC_FXC_HESSIAN.md, F3.3.4 and
        // D2.0's own commit for the record of that verification.
        std::vector<double> sigma_vec(static_cast<std::size_t>(npoints));
        {
            // gradient_squared() evaluates the entire grid: once, not per point.
            const Eigen::VectorXd ground_sigma = ground->total.gradient_squared();
            for (Eigen::Index p = 0; p < npoints; ++p)
                sigma_vec[static_cast<std::size_t>(p)] = ground_sigma(p);
        }

        std::vector<double> exc_x, vrho_x, vsigma_x;
        std::vector<double> exc_c, vrho_c, vsigma_c;
        auto vxc_x = exchange_functional.evaluate_gga_exc_vxc(
            rho_vec, sigma_vec, static_cast<int>(npoints), exc_x, vrho_x, vsigma_x);
        if (!vxc_x)
            return std::unexpected("compute_analytic_xc_hessian_vector_product: " + vxc_x.error());
        auto vxc_c = correlation_functional.evaluate_gga_exc_vxc(
            rho_vec, sigma_vec, static_cast<int>(npoints), exc_c, vrho_c, vsigma_c);
        if (!vxc_c)
            return std::unexpected("compute_analytic_xc_hessian_vector_product: " + vxc_c.error());

        std::vector<double> v2rho2_x, v2rhosigma_x, v2sigma2_x;
        std::vector<double> v2rho2_c, v2rhosigma_c, v2sigma2_c;
        auto fxc_x = exchange_functional.evaluate_gga_fxc(
            rho_vec, sigma_vec, static_cast<int>(npoints), v2rho2_x, v2rhosigma_x, v2sigma2_x);
        if (!fxc_x)
            return std::unexpected("compute_analytic_xc_hessian_vector_product: " + fxc_x.error());
        auto fxc_c = correlation_functional.evaluate_gga_fxc(
            rho_vec, sigma_vec, static_cast<int>(npoints), v2rho2_c, v2rhosigma_c, v2sigma2_c);
        if (!fxc_c)
            return std::unexpected("compute_analytic_xc_hessian_vector_product: " + fxc_c.error());
        // vsigma_c feeds the GGA T3 term (2*vsigma*delta_grad_rho), so it must
        // be dropped alongside the fxc_c arrays for a combined XC functional.
        drop_correlation_if_combined(exchange_functional, v2rho2_c, v2rhosigma_c, v2sigma2_c, vsigma_c);

        for (Eigen::Index p = 0; p < npoints; ++p)
        {
            const double weight = molecular_grid.points(p, 3);
            if (weight == 0.0)
                continue;

            const std::size_t pi = static_cast<std::size_t>(p);
            const double g_dot_dg = ground->total.grad_x(p) * trial->total.grad_x(p) +
                                     ground->total.grad_y(p) * trial->total.grad_y(p) +
                                     ground->total.grad_z(p) * trial->total.grad_z(p);
            const double drho = trial->total.rho(p);

            const double v2rho2_total = v2rho2_x[pi] + v2rho2_c[pi];
            const double v2rhosigma_total = v2rhosigma_x[pi] + v2rhosigma_c[pi];
            const double v2sigma2_total = v2sigma2_x[pi] + v2sigma2_c[pi];
            const double vsigma_total = vsigma_x[pi] + vsigma_c[pi];

            const double delta_vrho = v2rho2_total * drho + 2.0 * v2rhosigma_total * g_dot_dg;
            const double delta_vsigma = v2rhosigma_total * drho + 2.0 * v2sigma2_total * g_dot_dg;

            const Eigen::Vector3d grad_rho{ground->total.grad_x(p), ground->total.grad_y(p),
                                           ground->total.grad_z(p)};
            const Eigen::Vector3d delta_grad_rho{trial->total.grad_x(p), trial->total.grad_y(p),
                                                 trial->total.grad_z(p)};

            const Eigen::Vector3d delta_gradient_term =
                2.0 * delta_vsigma * grad_rho + 2.0 * vsigma_total * delta_grad_rho;

            const auto phi = ao_grid.values.row(p).transpose();
            // ks_matrix.cpp's gradient_projection has internal linkage;
            // inlined here rather than exposing it (same formula:
            // coefficient . (grad_x,grad_y,grad_z) row at this point).
            const Eigen::VectorXd projected = delta_gradient_term.x() * ao_grid.grad_x.row(p).transpose() +
                                               delta_gradient_term.y() * ao_grid.grad_y.row(p).transpose() +
                                               delta_gradient_term.z() * ao_grid.grad_z.row(p).transpose();

            delta_v_xc_ao.noalias() += (weight * delta_vrho) * (phi * phi.transpose());
            delta_v_xc_ao.noalias() += weight * (phi * projected.transpose() + projected * phi.transpose());
        }

        return delta_v_xc_ao;
    }

    Eigen::VectorXd orbital_energy_difference_diagonal(
        const Eigen::Ref<const Eigen::VectorXd> &eps,
        int n_occ)
    {
        return HartreeFock::RotationBlock{n_occ, eps.size() - n_occ}.gaps(eps);
    }

    struct UKSXCKernelData
    {
        AOGridEvaluation ao;
        Eigen::VectorXd weights;
        DensityChannelOnGrid ground_a, ground_b;
        // Per point, Libxc's polarized layouts, exchange + correlation summed:
        // rr = v2rho2 [aa,ab,bb]; rs = v2rhosigma [a-aa,a-ab,a-bb,b-aa,b-ab,
        // b-bb]; ss = v2sigma2 [aa-aa,aa-ab,aa-bb,ab-ab,ab-bb,bb-bb];
        // vs = vsigma [aa,ab,bb]. Meta-GGA (docs/META_GGA_SCOPE.md step 3):
        // rt = v2rhotau [a-a,a-b,b-a,b-b]; st = v2sigmatau [aa-a,aa-b,ab-a,
        // ab-b,bb-a,bb-b]; tt = v2tau2 [aa,ab,bb].
        std::vector<double> rr, rs, ss, vs, rt, st, tt;
        bool gga = false;  // any sigma dependence (GGA or meta-GGA)
        bool meta = false; // any tau dependence
    };

    std::expected<UKSXCKernel,std::string> prepare_uks_xc_kernel(
        const MolecularGrid &grid, const AOGridEvaluation &ao,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_beta,
        const XC::Functional &x, const XC::Functional &c)
    {
        const auto n = ao.npoints(), nb = ao.nbasis();
        // A combined XC entry carries its correlation in the exchange slot,
        // so the configured correlation is ignored (as in the KS matrix).
        std::vector<const XC::Functional *> parts{&x};
        if (!x.is_combined_exchange_correlation())
            parts.push_back(&c);
        for (const auto *f : parts)
            if (!f->is_supported_semilocal())
                return std::unexpected("UKS XC kernel: " + f->name() +
                                       " is not an LDA, GGA or tau-only meta-GGA functional");
        if (n < 0 || n > std::numeric_limits<int>::max() || nb <= 0 || grid.points.rows() != n ||
            ground_alpha.rows() != nb || ground_beta.rows() != nb)
            return std::unexpected("UKS XC kernel: grid, AO and density dimensions disagree.");
        auto data = std::make_shared<UKSXCKernelData>();
        for (const auto *f : parts)
        {
            data->gga = data->gga || f->is_gga_like() || f->is_meta_gga_like();
            data->meta = data->meta || f->is_meta_gga_like();
        }
        auto ground = evaluate_density_on_grid(ao, ground_alpha, ground_beta, 0, -1, data->meta);
        if (!ground)
            return std::unexpected("UKS XC kernel: " + ground.error());
        data->ao = ao;
        data->weights = grid.points.col(3);
        data->ground_a = std::move(ground->alpha);
        data->ground_b = std::move(ground->beta);

        const std::size_t np = static_cast<std::size_t>(n);
        std::vector<double> rho(2 * np), sigma, tau;
        for (std::size_t p = 0; p < np; ++p)
        {
            rho[2 * p] = data->ground_a.rho(static_cast<Eigen::Index>(p));
            rho[2 * p + 1] = data->ground_b.rho(static_cast<Eigen::Index>(p));
        }
        data->rr.assign(3 * np, 0.0);
        if (data->gga)
        {
            sigma.resize(3 * np);
            const auto &ga = data->ground_a;
            const auto &gb = data->ground_b;
            for (std::size_t p = 0; p < np; ++p)
            {
                const auto i = static_cast<Eigen::Index>(p);
                sigma[3 * p] = ga.grad_x(i) * ga.grad_x(i) + ga.grad_y(i) * ga.grad_y(i) + ga.grad_z(i) * ga.grad_z(i);
                sigma[3 * p + 1] = ga.grad_x(i) * gb.grad_x(i) + ga.grad_y(i) * gb.grad_y(i) + ga.grad_z(i) * gb.grad_z(i);
                sigma[3 * p + 2] = gb.grad_x(i) * gb.grad_x(i) + gb.grad_y(i) * gb.grad_y(i) + gb.grad_z(i) * gb.grad_z(i);
            }
            data->rs.assign(6 * np, 0.0);
            data->ss.assign(6 * np, 0.0);
            data->vs.assign(3 * np, 0.0);
        }
        if (data->meta)
        {
            tau.resize(2 * np);
            for (std::size_t p = 0; p < np; ++p)
            {
                tau[2 * p] = data->ground_a.tau(static_cast<Eigen::Index>(p));
                tau[2 * p + 1] = data->ground_b.tau(static_cast<Eigen::Index>(p));
            }
            data->rt.assign(4 * np, 0.0);
            data->st.assign(6 * np, 0.0);
            data->tt.assign(3 * np, 0.0);
        }
        const auto add = [](std::vector<double> &into, const std::vector<double> &from)
        {
            if (from.size() != into.size()) return false;
            for (std::size_t k = 0; k < into.size(); ++k)
                into[k] += from[k];
            return true;
        };
        // Each functional adds the derivatives its own family has.
        for (const auto *f : parts)
        {
            std::vector<double> exc, vrho, vs, vtau, rr, rs, ss, rt, st, tt;
            bool ok = true;
            if (f->is_lda_like())
            {
                auto e = f->evaluate_lda_fxc(rho, static_cast<int>(n), rr);
                if (!e) return std::unexpected("UKS XC kernel: " + e.error());
                ok = add(data->rr, rr);
            }
            else if (f->is_gga_like())
            {
                auto v = f->evaluate_gga_exc_vxc(rho, sigma, static_cast<int>(n), exc, vrho, vs);
                if (!v) return std::unexpected("UKS XC kernel: " + v.error());
                auto e = f->evaluate_gga_fxc(rho, sigma, static_cast<int>(n), rr, rs, ss);
                if (!e) return std::unexpected("UKS XC kernel: " + e.error());
                ok = add(data->rr, rr) && add(data->rs, rs) && add(data->ss, ss) && add(data->vs, vs);
            }
            else
            {
                std::vector<double> vsig;
                auto v = f->evaluate_mgga_exc_vxc(rho, sigma, tau, static_cast<int>(n), exc, vrho, vsig, vtau);
                if (!v) return std::unexpected("UKS XC kernel: " + v.error());
                auto e = f->evaluate_mgga_fxc(rho, sigma, tau, static_cast<int>(n), rr, rs, rt, ss, st, tt);
                if (!e) return std::unexpected("UKS XC kernel: " + e.error());
                ok = add(data->rr, rr) && add(data->rs, rs) && add(data->ss, ss) && add(data->vs, vsig) &&
                     add(data->rt, rt) && add(data->st, st) && add(data->tt, tt);
            }
            if (!ok)
                return std::unexpected("UKS XC kernel: invalid functional derivative arrays.");
        }
        return UKSXCKernel(std::move(data));
    }

    std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string> UKSXCKernel::apply(
        const Eigen::Ref<const Eigen::MatrixXd> &trial_alpha, const Eigen::Ref<const Eigen::MatrixXd> &trial_beta) const
    {
        auto out = apply_batch({Eigen::MatrixXd(trial_alpha)}, {Eigen::MatrixXd(trial_beta)});
        if (!out) return std::unexpected(out.error());
        return std::move(out->front());
    }

    std::expected<std::vector<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>>, std::string> UKSXCKernel::apply_batch(
        const std::vector<Eigen::MatrixXd> &trial_alpha, const std::vector<Eigen::MatrixXd> &trial_beta) const
    {
        if (!data_) return std::unexpected("UKS XC kernel: moved-from kernel.");
        const auto &d = *data_;
        const auto &ao = d.ao;
        const Eigen::Index nbasis = ao.nbasis(), npoints = ao.npoints();
        const std::size_t k = trial_alpha.size();
        if (k == 0 || trial_beta.size() != k)
            return std::unexpected("UKS XC kernel: invalid trial batch.");
        std::vector<DensityOnGrid> trial;
        trial.reserve(k);
        for (std::size_t t = 0; t < k; ++t)
        {
            if (trial_alpha[t].rows() != nbasis || trial_beta[t].rows() != nbasis)
                return std::unexpected("UKS XC kernel: invalid trial density.");
            auto dens = evaluate_density_on_grid(ao, trial_alpha[t], trial_beta[t], 0, -1, d.meta);
            if (!dens) return std::unexpected("UKS XC kernel: " + dens.error());
            trial.push_back(std::move(*dens));
        }
        const auto &ga = d.ground_a;
        const auto &gb = d.ground_b;

        // Each output is Z + Zᵀ with Z = Σ_blocks φᵀ (½ φ∘c + p): the LDA
        // term φᵀ(φ∘c) is symmetric, so ½ of it plus its transpose restores
        // it, and the GGA term φᵀp + pᵀφ is the transpose pair. One product
        // φᵀ [·]_{2k channels} per 128-point block serves every trial.
        //
        // Blocks go round-robin into fixed bins, each bin's blocks in
        // increasing order, bins summed in bin order: the result does not
        // depend on the thread count (the fused Fock build's rule).
        constexpr Eigen::Index kPointBlock = 128;
        const Eigen::Index nblocks = (npoints + kPointBlock - 1) / kPointBlock;
        const Eigen::Index nch = static_cast<Eigen::Index>(2 * k);
        // ponytail: 64 bins, fewer once 64 x 2k x nb^2 doubles pass 256 MB.
        const std::size_t per_bin = sizeof(double) * static_cast<std::size_t>(nch * nbasis * nbasis);
        const std::size_t n_bins = std::clamp<std::size_t>((std::size_t{256} << 20) / std::max<std::size_t>(per_bin, 1), 8, 64);
        std::vector<Eigen::MatrixXd> partial(n_bins, Eigen::MatrixXd::Zero(nbasis, nch * nbasis));

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
        for (std::size_t bin = 0; bin < n_bins; ++bin)
        {
            Eigen::MatrixXd rhs; // count x (2k nb)
            std::array<Eigen::MatrixXd, 3> rhs_tau; // meta-GGA: diag(w dvtau / 4) grad_k phi
            Eigen::VectorXd ca, cb, ua, ub;
            Eigen::MatrixXd tva, tvb;
            for (Eigen::Index blk = static_cast<Eigen::Index>(bin); blk < nblocks;
                 blk += static_cast<Eigen::Index>(n_bins))
            {
                const Eigen::Index first = blk * kPointBlock;
                const Eigen::Index count = std::min(kPointBlock, npoints - first);
                const auto phi = ao.values.middleRows(first, count);
                rhs.resize(count, nch * nbasis);
                if (d.meta)
                    for (auto &r : rhs_tau)
                        r.resize(count, nch * nbasis);
                ca.resize(count), cb.resize(count);
                ua.resize(count), ub.resize(count);
                tva.resize(count, 3), tvb.resize(count, 3);
                for (std::size_t t = 0; t < k; ++t)
                {
                    const auto &ta = trial[t].alpha;
                    const auto &tb = trial[t].beta;
                    for (Eigen::Index local = 0; local < count; ++local)
                    {
                        const Eigen::Index p = first + local;
                        const std::size_t i = static_cast<std::size_t>(p);
                        const double w = d.weights(p);
                        const double dra = ta.rho(p), drb = tb.rho(p);
                        const double rr_aa = d.rr[3 * i], rr_ab = d.rr[3 * i + 1], rr_bb = d.rr[3 * i + 2];
                        if (!d.gga)
                        {
                            ca(local) = w * (rr_aa * dra + rr_ab * drb);
                            cb(local) = w * (rr_ab * dra + rr_bb * drb);
                            continue;
                        }
                        const Eigen::Vector3d gra{ga.grad_x(p), ga.grad_y(p), ga.grad_z(p)};
                        const Eigen::Vector3d grb{gb.grad_x(p), gb.grad_y(p), gb.grad_z(p)};
                        const Eigen::Vector3d dga{ta.grad_x(p), ta.grad_y(p), ta.grad_z(p)};
                        const Eigen::Vector3d dgb{tb.grad_x(p), tb.grad_y(p), tb.grad_z(p)};
                        const double *rs = &d.rs[6 * i], *ss = &d.ss[6 * i], *vs = &d.vs[3 * i];
                        const double dsaa = 2.0 * gra.dot(dga);
                        const double dsab = grb.dot(dga) + gra.dot(dgb);
                        const double dsbb = 2.0 * grb.dot(dgb);

                        double dvrho_a = rr_aa * dra + rr_ab * drb + rs[0] * dsaa + rs[1] * dsab + rs[2] * dsbb;
                        double dvsaa = rs[0] * dra + rs[3] * drb + ss[0] * dsaa + ss[1] * dsab + ss[2] * dsbb;
                        double dvsab_a = rs[1] * dra + rs[4] * drb + ss[1] * dsaa + ss[3] * dsab + ss[4] * dsbb;
                        double dvrho_b = rr_bb * drb + rr_ab * dra + rs[5] * dsbb + rs[4] * dsab + rs[3] * dsaa;
                        double dvsbb = rs[5] * drb + rs[2] * dra + ss[5] * dsbb + ss[4] * dsab + ss[2] * dsaa;
                        double dvsab_b = rs[4] * drb + rs[1] * dra + ss[4] * dsbb + ss[3] * dsab + ss[1] * dsaa;
                        if (d.meta)
                        {
                            // The tau couplings, and dvtau for the V^tau term.
                            const double dta = ta.tau(p), dtb = tb.tau(p);
                            const double *rt = &d.rt[4 * i], *st = &d.st[6 * i], *tt = &d.tt[3 * i];
                            dvrho_a += rt[0] * dta + rt[1] * dtb;
                            dvrho_b += rt[2] * dta + rt[3] * dtb;
                            dvsaa += st[0] * dta + st[1] * dtb;
                            dvsab_a += st[2] * dta + st[3] * dtb;
                            dvsab_b += st[2] * dta + st[3] * dtb;
                            dvsbb += st[4] * dta + st[5] * dtb;
                            const double dvtau_a = rt[0] * dra + rt[2] * drb + st[0] * dsaa + st[2] * dsab +
                                                   st[4] * dsbb + tt[0] * dta + tt[1] * dtb;
                            const double dvtau_b = rt[1] * dra + rt[3] * drb + st[1] * dsaa + st[3] * dsab +
                                                   st[5] * dsbb + tt[1] * dta + tt[2] * dtb;
                            ua(local) = 0.25 * w * dvtau_a;
                            ub(local) = 0.25 * w * dvtau_b;
                        }
                        ca(local) = w * dvrho_a;
                        tva.row(local) = w * (2.0 * dvsaa * gra + 2.0 * vs[0] * dga + dvsab_a * grb + vs[1] * dgb).transpose();
                        cb(local) = w * dvrho_b;
                        tvb.row(local) = w * (2.0 * dvsbb * grb + 2.0 * vs[2] * dgb + dvsab_b * gra + vs[1] * dga).transpose();
                    }
                    auto ra = rhs.middleCols(static_cast<Eigen::Index>(2 * t) * nbasis, nbasis);
                    auto rb = rhs.middleCols(static_cast<Eigen::Index>(2 * t + 1) * nbasis, nbasis);
                    ra = 0.5 * (phi.array().colwise() * ca.array()).matrix();
                    rb = 0.5 * (phi.array().colwise() * cb.array()).matrix();
                    if (d.gga)
                    {
                        const auto gx = ao.grad_x.middleRows(first, count), gy = ao.grad_y.middleRows(first, count),
                                   gz = ao.grad_z.middleRows(first, count);
                        ra.array() += gx.array().colwise() * tva.col(0).array() +
                                      gy.array().colwise() * tva.col(1).array() +
                                      gz.array().colwise() * tva.col(2).array();
                        rb.array() += gx.array().colwise() * tvb.col(0).array() +
                                      gy.array().colwise() * tvb.col(1).array() +
                                      gz.array().colwise() * tvb.col(2).array();
                    }
                    if (d.meta)
                    {
                        // V^tau response, sum_k grad_k phi^T diag(w dvtau / 2) grad_k phi,
                        // halved once more by the closing Z + Z^T.
                        const std::array<decltype(ao.grad_x.middleRows(first, count)), 3> g{
                            ao.grad_x.middleRows(first, count), ao.grad_y.middleRows(first, count),
                            ao.grad_z.middleRows(first, count)};
                        for (int q = 0; q < 3; ++q)
                        {
                            rhs_tau[q].middleCols(static_cast<Eigen::Index>(2 * t) * nbasis, nbasis) =
                                (g[q].array().colwise() * ua.array()).matrix();
                            rhs_tau[q].middleCols(static_cast<Eigen::Index>(2 * t + 1) * nbasis, nbasis) =
                                (g[q].array().colwise() * ub.array()).matrix();
                        }
                    }
                }
                partial[bin].noalias() += phi.transpose() * rhs;
                if (d.meta)
                {
                    partial[bin].noalias() += ao.grad_x.middleRows(first, count).transpose() * rhs_tau[0];
                    partial[bin].noalias() += ao.grad_y.middleRows(first, count).transpose() * rhs_tau[1];
                    partial[bin].noalias() += ao.grad_z.middleRows(first, count).transpose() * rhs_tau[2];
                }
            }
        }
        Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(nbasis, nch * nbasis);
        for (const auto &part : partial)
            Z += part;
        std::vector<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>> out;
        out.reserve(k);
        for (std::size_t t = 0; t < k; ++t)
        {
            const auto za = Z.middleCols(static_cast<Eigen::Index>(2 * t) * nbasis, nbasis);
            const auto zb = Z.middleCols(static_cast<Eigen::Index>(2 * t + 1) * nbasis, nbasis);
            Eigen::MatrixXd oa = za + za.transpose(), ob = zb + zb.transpose();
            if (!oa.allFinite() || !ob.allFinite())
                return std::unexpected("UKS XC kernel: nonfinite action.");
            out.emplace_back(std::move(oa), std::move(ob));
        }
        return out;
    }

    std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
    compute_analytic_xc_hessian_vector_product_polarized(
        const MolecularGrid &molecular_grid,
        const AOGridEvaluation &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_beta_density,
        const Eigen::Ref<const Eigen::MatrixXd> &trial_alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &trial_beta_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional)
    {
        auto kernel = prepare_uks_xc_kernel(molecular_grid, ao_grid, ground_alpha_density, ground_beta_density,
                                            exchange_functional, correlation_functional);
        if (!kernel)
            return std::unexpected("compute_analytic_xc_hessian_vector_product_polarized: " + kernel.error());
        return kernel->apply(trial_alpha_density, trial_beta_density);
    }

    std::expected<RKSXCNuclearTerms, std::string> rks_xc_nuclear_terms(
        const MolecularGrid &grid, const AOGridEvaluation &ao, const AOGridHessian &aoh, const AOGridThird *ao3,
        const std::vector<int> &ao_atom, std::size_t natoms, const Eigen::Ref<const Eigen::MatrixXd> &P,
        const XC::Functional &x, const XC::Functional &c)
    {
        const Eigen::Index n = ao.npoints(), nb = ao.nbasis();
        const Eigen::Index ncoord = static_cast<Eigen::Index>(3 * natoms);
        const bool gga = x.is_gga_like();
        if (gga != c.is_gga_like() || (!gga && !x.is_lda_like()) || x.is_meta_gga_like() || c.is_meta_gga_like())
            return std::unexpected("RKS XC Hessian terms: LDA or GGA only");
        if (x.spin() != XC::Spin::Unpolarized || c.spin() != XC::Spin::Unpolarized || grid.points.rows() != n ||
            P.rows() != nb || P.cols() != nb || static_cast<Eigen::Index>(ao_atom.size()) != nb || aoh.npoints() != n ||
            aoh.nbasis() != nb || n > std::numeric_limits<int>::max() ||
            (gga && (!ao3 || ao3->d[0].rows() != n || ao3->d[0].cols() != nb)))
            return std::unexpected("RKS XC Hessian terms: inconsistent grid, AO, density or functional arguments");

        const Eigen::MatrixXd *G[3] = {&ao.grad_x, &ao.grad_y, &ao.grad_z};
        const Eigen::MatrixXd *H2[3][3] = {{&aoh.h_xx, &aoh.h_xy, &aoh.h_xz},
                                           {&aoh.h_xy, &aoh.h_yy, &aoh.h_yz},
                                           {&aoh.h_xz, &aoh.h_yz, &aoh.h_zz}};
        // Ground density, its gradient (GGA), and the XC derivatives, weighted:
        // u = w v_ρ, g_k = 2 w v_σ ∂_k ρ, and the second derivatives wrr, wrs, wss.
        const Eigen::MatrixXd phiP = ao.values * P;
        const Eigen::VectorXd rho = ao.values.cwiseProduct(phiP).rowwise().sum();
        std::array<Eigen::MatrixXd, 3> gP; // (∂_k φ) P
        Eigen::MatrixXd grad_rho = Eigen::MatrixXd::Zero(n, 3);
        if (gga)
            for (int k = 0; k < 3; ++k)
            {
                gP[static_cast<std::size_t>(k)] = (*G[k]) * P;
                grad_rho.col(k) = 2.0 * G[k]->cwiseProduct(phiP).rowwise().sum();
            }
        const int ni = static_cast<int>(n);
        std::vector<double> rv(rho.data(), rho.data() + n), sv, exc, vx, vc, sx, sc, rrx, rrc, rsx, rsc, ssx, ssc;
        if (gga)
        {
            sv.resize(static_cast<std::size_t>(n));
            for (Eigen::Index p = 0; p < n; ++p)
                sv[static_cast<std::size_t>(p)] = grad_rho.row(p).squaredNorm();
            for (auto r : {x.evaluate_gga_exc_vxc(rv, sv, ni, exc, vx, sx), c.evaluate_gga_exc_vxc(rv, sv, ni, exc, vc, sc),
                           x.evaluate_gga_fxc(rv, sv, ni, rrx, rsx, ssx), c.evaluate_gga_fxc(rv, sv, ni, rrc, rsc, ssc)})
                if (!r)
                    return std::unexpected("RKS XC Hessian terms: " + r.error());
            drop_correlation_if_combined(x, vc, sc, rrc, rsc, ssc);
        }
        else
        {
            for (auto r : {x.evaluate_lda_exc_vxc(rv, ni, exc, vx), c.evaluate_lda_exc_vxc(rv, ni, exc, vc),
                           x.evaluate_lda_fxc(rv, ni, rrx), c.evaluate_lda_fxc(rv, ni, rrc)})
                if (!r)
                    return std::unexpected("RKS XC Hessian terms: " + r.error());
            drop_correlation_if_combined(x, vc, rrc);
        }
        const auto at = [](const std::vector<double> &v, Eigen::Index p) { return v.empty() ? 0.0 : v[static_cast<std::size_t>(p)]; };
        Eigen::VectorXd u(n), wvs(n), wrr(n), wrs(n), wss(n);
        for (Eigen::Index p = 0; p < n; ++p)
        {
            const double w = grid.points(p, 3);
            u(p) = w * (at(vx, p) + at(vc, p));
            wvs(p) = w * (at(sx, p) + at(sc, p));
            wrr(p) = w * (at(rrx, p) + at(rrc, p));
            wrs(p) = w * (at(rsx, p) + at(rsc, p));
            wss(p) = w * (at(ssx, p) + at(ssc, p));
        }
        Eigen::MatrixXd g(n, 3); // 2 w v_σ ∇ρ
        for (int k = 0; k < 3; ++k)
            g.col(k) = 2.0 * wvs.cwiseProduct(grad_rho.col(k));

        std::vector<std::vector<Eigen::Index>> cols(natoms);
        for (Eigen::Index mu = 0; mu < nb; ++mu)
            cols[static_cast<std::size_t>(ao_atom[static_cast<std::size_t>(mu)])].push_back(mu);
        const auto masked = [&](const Eigen::MatrixXd &M, std::size_t A)
        {
            Eigen::MatrixXd out = Eigen::MatrixXd::Zero(M.rows(), M.cols());
            for (const Eigen::Index mu : cols[A])
                out.col(mu) = M.col(mu);
            return out;
        };
        const auto rowsum = [](const Eigen::MatrixXd &A, const Eigen::MatrixXd &B) -> Eigen::VectorXd
        { return A.cwiseProduct(B).rowwise().sum(); };

        // Per coordinate x = (A, q): ρ^x = −2 Σ_{μ∈A} ∂_q φ_μ (φP)_μ and, GGA,
        // ∇_k ρ^x = −2 Σ_{μ∈A} [∂_k∂_q φ_μ (φP)_μ + ∂_q φ_μ (∂_k φ P)_μ], σ^x = 2 ∇ρ·∇ρ^x.
        Eigen::MatrixXd R(n, ncoord), S = Eigen::MatrixXd::Zero(n, ncoord);
        std::array<Eigen::MatrixXd, 3> GR;
        for (auto &m : GR)
            m = Eigen::MatrixXd::Zero(n, ncoord);
        for (std::size_t A = 0; A < natoms; ++A)
            for (int q = 0; q < 3; ++q)
            {
                const Eigen::Index xi = static_cast<Eigen::Index>(3 * A + static_cast<std::size_t>(q));
                const Eigen::MatrixXd Gq = masked(*G[q], A);
                R.col(xi) = -2.0 * rowsum(Gq, phiP);
                if (!gga)
                    continue;
                for (int k = 0; k < 3; ++k)
                {
                    GR[static_cast<std::size_t>(k)].col(xi) =
                        -2.0 * (rowsum(masked(*H2[k][q], A), phiP) + rowsum(Gq, gP[static_cast<std::size_t>(k)]));
                    S.col(xi) += 2.0 * grad_rho.col(k).cwiseProduct(GR[static_cast<std::size_t>(k)].col(xi));
                }
            }

        // Second-derivative terms: ∫ w [f_ρρ ρ^x ρ^y + f_ρσ(ρ^x σ^y + σ^x ρ^y) + f_σσ σ^x σ^y]
        // + ∫ 2 w v_σ ∇ρ^x·∇ρ^y.
        RKSXCNuclearTerms out;
        out.hessian = R.transpose() * wrr.asDiagonal() * R;
        if (gga)
        {
            const Eigen::MatrixXd RS = R.transpose() * wrs.asDiagonal() * S;
            out.hessian += RS + RS.transpose() + S.transpose() * wss.asDiagonal() * S;
            for (int k = 0; k < 3; ++k)
                out.hessian += GR[static_cast<std::size_t>(k)].transpose() * (2.0 * wvs).asDiagonal() *
                               GR[static_cast<std::size_t>(k)];
        }

        // ∫ [u ρ^{xy} + g·∇ρ^{xy}], x = (A, p), y = (B, q):
        //   one atom, A = B:  2 Σ_{μ∈A} [(u ∂_p∂_q φ + g·∇∂_p∂_q φ)_μ (φP)_μ + ∂_p∂_q φ_μ (g·∇φ P)_μ]
        //   across atoms:     2 Σ_{μ∈A} [(u ∂_p φ + g·∇∂_p φ)_μ (∂_q φ_B P)_μ + ∂_p φ_μ (g·∇∂_q φ_B P)_μ]
        // with φ_B the AOs of atom B and g·∇X = Σ_k g_k ∘ ∂_k X (rows scaled).
        const auto g_dot = [&](const std::array<const Eigen::MatrixXd *, 3> &d)
        {
            Eigen::MatrixXd out = Eigen::MatrixXd::Zero(n, nb);
            for (int k = 0; k < 3; ++k)
                out += g.col(k).asDiagonal() * (*d[static_cast<std::size_t>(k)]);
            return out;
        };
        const Eigen::MatrixXd gphiP = gga ? Eigen::MatrixXd(g_dot({&gP[0], &gP[1], &gP[2]})) : Eigen::MatrixXd();
        std::vector<Eigen::MatrixXd> GPy(static_cast<std::size_t>(ncoord)), HPy(static_cast<std::size_t>(ncoord));
        for (std::size_t B = 0; B < natoms; ++B)
            for (int q = 0; q < 3; ++q)
            {
                const std::size_t yi = 3 * B + static_cast<std::size_t>(q);
                GPy[yi] = masked(*G[q], B) * P;
                if (gga)
                    HPy[yi] = masked(g_dot({H2[0][q], H2[1][q], H2[2][q]}), B) * P;
            }
        for (std::size_t A = 0; A < natoms; ++A)
            for (int p = 0; p < 3; ++p)
            {
                const Eigen::Index xi = static_cast<Eigen::Index>(3 * A + static_cast<std::size_t>(p));
                const Eigen::MatrixXd Gp = masked(*G[p], A);
                Eigen::MatrixXd X = u.asDiagonal() * Gp;
                if (gga)
                    X += masked(g_dot({H2[0][p], H2[1][p], H2[2][p]}), A);
                for (Eigen::Index yj = 0; yj < ncoord; ++yj)
                {
                    double v = 2.0 * X.cwiseProduct(GPy[static_cast<std::size_t>(yj)]).sum();
                    if (gga)
                        v += 2.0 * Gp.cwiseProduct(HPy[static_cast<std::size_t>(yj)]).sum();
                    out.hessian(xi, yj) += v;
                }
                for (int q = 0; q < 3; ++q)
                {
                    const Eigen::MatrixXd Hpq = masked(*H2[p][q], A);
                    Eigen::MatrixXd Y = u.asDiagonal() * Hpq;
                    double v = 0.0;
                    if (gga)
                    {
                        Y += masked(g_dot({&ao3->at(0, p, q), &ao3->at(1, p, q), &ao3->at(2, p, q)}), A);
                        v += Hpq.cwiseProduct(gphiP).sum();
                    }
                    v += Y.cwiseProduct(phiP).sum();
                    out.hessian(xi, static_cast<Eigen::Index>(3 * A + static_cast<std::size_t>(q))) += 2.0 * v;
                }
            }

        // V^x: the AO motion, −(B + Bᵀ) with
        //   B = [(u ∂_q φ + g·∇∂_q φ)]_Aᵀ φ + [∂_q φ]_Aᵀ (g·∇φ),
        // and the density response φᵀ diag(w δv_ρ) φ + M + Mᵀ, M = Σ_k φᵀ diag(c_k) ∂_k φ,
        //   δv_ρ = f_ρρ ρ^x + f_ρσ σ^x,  c_k = 2 w δv_σ ∂_kρ + 2 w v_σ ∂_k ρ^x,  δv_σ = f_ρσ ρ^x + f_σσ σ^x.
        const Eigen::MatrixXd gphi = gga ? Eigen::MatrixXd(g_dot({G[0], G[1], G[2]})) : Eigen::MatrixXd();
        out.fock.resize(static_cast<std::size_t>(ncoord));
        for (std::size_t A = 0; A < natoms; ++A)
            for (int q = 0; q < 3; ++q)
            {
                const std::size_t xi = 3 * A + static_cast<std::size_t>(q);
                const Eigen::Index xc = static_cast<Eigen::Index>(xi);
                const Eigen::MatrixXd Gq = masked(*G[q], A);
                Eigen::MatrixXd Bm = (u.asDiagonal() * Gq).transpose() * ao.values;
                Eigen::VectorXd dvr = wrr.cwiseProduct(R.col(xc));
                if (gga)
                {
                    Bm += masked(g_dot({H2[0][q], H2[1][q], H2[2][q]}), A).transpose() * ao.values + Gq.transpose() * gphi;
                    dvr += wrs.cwiseProduct(S.col(xc));
                }
                out.fock[xi] = -(Bm + Bm.transpose()) + ao.values.transpose() * dvr.asDiagonal() * ao.values;
                if (gga)
                {
                    const Eigen::VectorXd dvs = wrs.cwiseProduct(R.col(xc)) + wss.cwiseProduct(S.col(xc));
                    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(nb, nb);
                    for (int k = 0; k < 3; ++k)
                    {
                        const Eigen::VectorXd ck = 2.0 * dvs.cwiseProduct(grad_rho.col(k)) +
                                                   2.0 * wvs.cwiseProduct(GR[static_cast<std::size_t>(k)].col(xc));
                        M += ao.values.transpose() * ck.asDiagonal() * (*G[k]);
                    }
                    out.fock[xi] += M + M.transpose();
                }
            }
        return out;
    }

} // namespace DFT
