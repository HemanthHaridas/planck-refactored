#include "analytic_hessian.h"
#include "base/rotation_block.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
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
        std::shared_ptr<const ScreenedAOGrid> ao; // shared, never copied
        Eigen::VectorXd weights;
        DensityChannelOnGrid ground;
        std::vector<double> rr, rs, ss, vs;
        bool gga = false;
    };

    namespace
    {
        bool dense_ao_well_formed(const AOGridEvaluation &ao)
        {
            const auto n=ao.npoints(),nb=ao.nbasis();
            for (const auto *m:{&ao.values,&ao.grad_x,&ao.grad_y,&ao.grad_z})
                if (m->rows()!=n || m->cols()!=nb || !m->allFinite())
                    return false;
            return true;
        }

        bool screened_ao_well_formed(const ScreenedAOGrid *ao)
        {
            return ao!=nullptr && ao->nbasis()>0 &&
                std::all_of(ao->buffer.begin(),ao->buffer.end(),[](double v){ return std::isfinite(v); });
        }

        // Adds a block's product, over its kept AOs, into the nb x (nch nb)
        // accumulator. A block that keeps every AO adds in place.
        template <class Product>
        void add_block_product(Eigen::MatrixXd &Z, const AOBlockView &blk, Eigen::Index nbasis,
                               Eigen::Index nch, Eigen::MatrixXd &scratch, const Product &product)
        {
            const Eigen::Index kc=blk.ncols();
            if (kc==nbasis)
            {
                Z.noalias()+=product;
                return;
            }
            scratch.noalias()=product;
            const auto &cols=*blk.cols;
            for (Eigen::Index t=0;t<nch;++t)
                for (Eigen::Index j=0;j<kc;++j)
                {
                    auto dst=Z.col(t*nbasis+cols[static_cast<std::size_t>(j)]);
                    const auto src=scratch.col(t*kc+j);
                    for (Eigen::Index i=0;i<kc;++i)
                        dst(cols[static_cast<std::size_t>(i)])+=src(i);
                }
        }
    }

    std::expected<RKSXCKernel,std::string> prepare_rks_xc_kernel(
        const MolecularGrid &grid, const AOGridEvaluation &ao,
        const Eigen::Ref<const Eigen::MatrixXd> &density,
        const XC::Functional &x, const XC::Functional &c)
    {
        if (!dense_ao_well_formed(ao))
            return std::unexpected("RKS XC cache: invalid AO gradient dimensions or values.");
        return prepare_rks_xc_kernel(grid,std::make_shared<const ScreenedAOGrid>(as_blocks(ao)),density,x,c);
    }

    std::expected<RKSXCKernel,std::string> prepare_rks_xc_kernel(
        const MolecularGrid &grid, std::shared_ptr<const ScreenedAOGrid> ao,
        const Eigen::Ref<const Eigen::MatrixXd> &density,
        const XC::Functional &x, const XC::Functional &c)
    {
        if (!screened_ao_well_formed(ao.get()))
            return std::unexpected("RKS XC cache: invalid AO blocks.");
        const auto n=ao->npoints(),nb=ao->nbasis();
        if (n<0 || n>std::numeric_limits<int>::max() || nb<=0 || grid.points.rows()!=n ||
            grid.points.cols()!=4 || !grid.points.allFinite() ||
            density.rows()!=nb || density.cols()!=nb || !density.allFinite() ||
            x.spin()!=XC::Spin::Unpolarized || c.spin()!=XC::Spin::Unpolarized ||
            x.is_lda_like()!=c.is_lda_like() || x.is_gga_like()!=c.is_gga_like() ||
            (!x.is_lda_like() && !x.is_gga_like()))
            return std::unexpected("RKS XC cache: invalid grid, density, spin or functional family.");
        auto ground=evaluate_density_on_grid(*ao,density);
        if (!ground) return std::unexpected("RKS XC cache: "+ground.error());
        auto data=std::make_shared<RKSXCKernelData>();
        data->ao=std::move(ao); data->weights=grid.points.col(3);
        data->ground=std::move(ground->total); data->gga=x.is_gga_like();
        std::vector<double> rho(static_cast<std::size_t>(n)),sigma;
        for (Eigen::Index p=0;p<n;++p) rho[p]=data->ground.rho(p);
        const bool separate_c = !x.is_combined_exchange_correlation();
        std::vector<double> rr_c,rs_c,ss_c,vs_c;
        if (!data->gga)
        {
            auto a=x.evaluate_lda_fxc(rho,static_cast<int>(n),data->rr);
            if (!a) return std::unexpected(a.error());
            if (separate_c)
            {
                auto b=c.evaluate_lda_fxc(rho,static_cast<int>(n),rr_c);
                if (!b) return std::unexpected(b.error());
            }
            else
                rr_c.assign(static_cast<std::size_t>(n), 0.0);
        }
        else
        {
            const Eigen::VectorXd sigma_grid=data->ground.gradient_squared();
            sigma.resize(static_cast<std::size_t>(n));
            for (Eigen::Index p=0;p<n;++p) sigma[p]=sigma_grid(p);
            std::vector<double> exc,vrho;
            auto a=x.evaluate_gga_exc_vxc(rho,sigma,static_cast<int>(n),exc,vrho,data->vs);
            if (!a) return std::unexpected(a.error());
            auto f=x.evaluate_gga_fxc(rho,sigma,static_cast<int>(n),data->rr,data->rs,data->ss);
            if (!f) return std::unexpected(f.error());
            if (separate_c)
            {
                auto b=c.evaluate_gga_exc_vxc(rho,sigma,static_cast<int>(n),exc,vrho,vs_c);
                if (!b) return std::unexpected(b.error());
                auto g=c.evaluate_gga_fxc(rho,sigma,static_cast<int>(n),rr_c,rs_c,ss_c);
                if (!g) return std::unexpected(g.error());
            }
            else
            {
                rr_c.assign(static_cast<std::size_t>(n), 0.0);
                rs_c.assign(static_cast<std::size_t>(n), 0.0);
                ss_c.assign(static_cast<std::size_t>(n), 0.0);
                vs_c.assign(static_cast<std::size_t>(n), 0.0);
            }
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
        // The AO blocks are shared with the prepared system, not owned.
        return sizeof(double)*(d.weights.size()+d.ground.rho.size()+d.ground.grad_x.size()+d.ground.grad_y.size()+d.ground.grad_z.size()+
            d.rr.size()+d.rs.size()+d.ss.size()+d.vs.size());
    }

    std::expected<Eigen::MatrixXd,std::string> RKSXCKernel::apply(
        const Eigen::Ref<const Eigen::MatrixXd> &density) const
    {
        auto out=apply_batch({Eigen::MatrixXd(density)});
        if (!out) return std::unexpected(out.error());
        return std::move(out->front());
    }

    std::expected<std::vector<Eigen::MatrixXd>,std::string> RKSXCKernel::apply_batch(
        const std::vector<Eigen::MatrixXd> &densities) const
    {
        if (!data_) return std::unexpected("RKS XC cache: moved-from kernel.");
        const auto &d=*data_;
        const ScreenedAOGrid &ao=*d.ao;
        const Eigen::Index npoints=ao.npoints(), nbasis=ao.nbasis();
        const std::size_t k=densities.size();
        if (k==0) return std::unexpected("RKS XC cache: empty trial batch.");
        std::vector<Eigen::MatrixXd> sym_densities;
        sym_densities.reserve(k);
        for (const auto &D:densities)
        {
            if (D.rows()!=nbasis || D.cols()!=nbasis || !D.allFinite())
                return std::unexpected("RKS XC cache: invalid trial density.");
            sym_densities.push_back(0.5 * (D + D.transpose()));
        }

        // Each output is Z + Zᵀ with Z = Σ_blocks φᵀ (½ φ∘c + Σ_k ∂_kφ∘t_k):
        // φᵀ(φ∘c) is symmetric, and the GGA term φᵀP + Pᵀφ is the transpose
        // pair. One product φᵀ [·]_{k trials} per 128-point block serves every
        // trial (the shape of UKSXCKernel::apply_batch). Blocks go into fixed
        // bins of contiguous blocks (fixed_bin_count), summed in bin order:
        // the result does not depend on the thread count.
        const Eigen::Index nblocks=ao_block_count(npoints);
        const Eigen::Index nch=static_cast<Eigen::Index>(k);
        const Eigen::Index nbins=fixed_bin_count(8.0*static_cast<double>(nch*nbasis*nbasis),nblocks);
        const Eigen::Index blocks_per_bin=(nblocks+nbins-1)/nbins;
        std::vector<Eigen::MatrixXd> partial(static_cast<std::size_t>(nbins));

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
        for (Eigen::Index bin=0;bin<nbins;++bin)
        {
            Eigen::MatrixXd &Z=partial[static_cast<std::size_t>(bin)];
            Z.setZero(nbasis,nch*nbasis);
            Eigen::MatrixXd rhs, product, D_sub, phiD;
            Eigen::VectorXd drho_v, dgx_v, dgy_v, dgz_v;
            Eigen::VectorXd coefficient, term_x, term_y, term_z;
            const Eigen::Index b_end=std::min(nblocks,(bin+1)*blocks_per_bin);
            for (Eigen::Index blk=bin*blocks_per_bin;blk<b_end;++blk)
            {
                const AOBlockView view=ao.block(blk);
                const Eigen::Index kc=view.ncols();
                if (kc==0) continue;
                const Eigen::Index first=view.p0;
                const Eigen::Index count=view.n;
                const auto &phi=view.phi;
                rhs.resize(count,nch*kc);
                coefficient.resize(count);
                if (d.gga) { term_x.resize(count); term_y.resize(count); term_z.resize(count); }
                for (std::size_t t=0;t<k;++t)
                {
                    if (view.cols)
                        D_sub = sym_densities[t](*view.cols, *view.cols);
                    const Eigen::MatrixXd &Dm = view.cols ? D_sub : sym_densities[t];
                    phiD.noalias() = phi * Dm;
                    drho_v = phi.cwiseProduct(phiD).rowwise().sum();
                    if (d.gga)
                    {
                        dgx_v = 2.0 * view.grad[0].cwiseProduct(phiD).rowwise().sum();
                        dgy_v = 2.0 * view.grad[1].cwiseProduct(phiD).rowwise().sum();
                        dgz_v = 2.0 * view.grad[2].cwiseProduct(phiD).rowwise().sum();
                    }
                    for (Eigen::Index local=0;local<count;++local)
                    {
                        const Eigen::Index p=first+local;
                        const std::size_t index=static_cast<std::size_t>(p);
                        const double drho=drho_v(local);
                        if (!d.gga)
                        {
                            coefficient(local)=d.weights(p)*d.rr[index]*drho;
                            continue;
                        }
                        const double dgx=dgx_v(local), dgy=dgy_v(local), dgz=dgz_v(local);
                        const double dot=d.ground.grad_x(p)*dgx+
                            d.ground.grad_y(p)*dgy+d.ground.grad_z(p)*dgz;
                        const double delta_vrho=d.rr[index]*drho+2.0*d.rs[index]*dot;
                        const double delta_vsigma=d.rs[index]*drho+2.0*d.ss[index]*dot;
                        coefficient(local)=d.weights(p)*delta_vrho;
                        term_x(local)=d.weights(p)*(2.0*delta_vsigma*d.ground.grad_x(p)+2.0*d.vs[index]*dgx);
                        term_y(local)=d.weights(p)*(2.0*delta_vsigma*d.ground.grad_y(p)+2.0*d.vs[index]*dgy);
                        term_z(local)=d.weights(p)*(2.0*delta_vsigma*d.ground.grad_z(p)+2.0*d.vs[index]*dgz);
                    }
                    auto r=rhs.middleCols(static_cast<Eigen::Index>(t)*kc,kc);
                    r=0.5*(phi.array().colwise()*coefficient.array()).matrix();
                    if (d.gga)
                        r.array()+=view.grad[0].array().colwise()*term_x.array()+
                                   view.grad[1].array().colwise()*term_y.array()+
                                   view.grad[2].array().colwise()*term_z.array();
                }
                add_block_product(Z,view,nbasis,nch,product,phi.transpose()*rhs);
            }
        }
        Eigen::MatrixXd Z=Eigen::MatrixXd::Zero(nbasis,nch*nbasis);
        for (const auto &part:partial)
            Z+=part;
        std::vector<Eigen::MatrixXd> out;
        out.reserve(k);
        for (std::size_t t=0;t<k;++t)
        {
            const auto z=Z.middleCols(static_cast<Eigen::Index>(t)*nbasis,nbasis);
            Eigen::MatrixXd o=z+z.transpose();
            if (!o.allFinite()) return std::unexpected("RKS XC cache: nonfinite action.");
            out.push_back(std::move(o));
        }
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
        std::shared_ptr<const ScreenedAOGrid> ao; // shared, never copied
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
        if (!dense_ao_well_formed(ao))
            return std::unexpected("UKS XC kernel: invalid AO gradient dimensions or values.");
        return prepare_uks_xc_kernel(grid, std::make_shared<const ScreenedAOGrid>(as_blocks(ao)),
                                     ground_alpha, ground_beta, x, c);
    }

    std::expected<UKSXCKernel,std::string> prepare_uks_xc_kernel(
        const MolecularGrid &grid, std::shared_ptr<const ScreenedAOGrid> ao,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_beta,
        const XC::Functional &x, const XC::Functional &c)
    {
        if (!screened_ao_well_formed(ao.get()))
            return std::unexpected("UKS XC kernel: invalid AO blocks.");
        const auto n = ao->npoints(), nb = ao->nbasis();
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
        auto ground = evaluate_density_on_grid(*ao, ground_alpha, ground_beta, 0, -1, data->meta);
        if (!ground)
            return std::unexpected("UKS XC kernel: " + ground.error());
        data->ao = std::move(ao);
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
        const ScreenedAOGrid &ao = *d.ao;
        const Eigen::Index nbasis = ao.nbasis(), npoints = ao.npoints();
        const std::size_t k = trial_alpha.size();
        if (k == 0 || trial_beta.size() != k)
            return std::unexpected("UKS XC kernel: invalid trial batch.");
        std::vector<Eigen::MatrixXd> sym_a, sym_b;
        sym_a.reserve(k);
        sym_b.reserve(k);
        for (std::size_t t = 0; t < k; ++t)
        {
            if (trial_alpha[t].rows() != nbasis || trial_alpha[t].cols() != nbasis ||
                trial_beta[t].rows() != nbasis || trial_beta[t].cols() != nbasis ||
                !trial_alpha[t].allFinite() || !trial_beta[t].allFinite())
                return std::unexpected("UKS XC kernel: invalid trial density.");
            sym_a.push_back(0.5 * (trial_alpha[t] + trial_alpha[t].transpose()));
            sym_b.push_back(0.5 * (trial_beta[t] + trial_beta[t].transpose()));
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
            Eigen::MatrixXd rhs, product, Da_sub, Db_sub, phiDa, phiDb, gDa, gDb; // rhs: count x (2k kc)
            std::array<Eigen::MatrixXd, 3> rhs_tau; // meta-GGA: diag(w dvtau / 4) grad_k phi
            Eigen::VectorXd dra_v, drb_v, dta_v, dtb_v, ca, cb, ua, ub;
            Eigen::MatrixXd dga_m, dgb_m, tva, tvb;
            for (Eigen::Index blk = static_cast<Eigen::Index>(bin); blk < nblocks;
                 blk += static_cast<Eigen::Index>(n_bins))
            {
                const AOBlockView view = ao.block(blk);
                const Eigen::Index kc = view.ncols();
                if (kc == 0)
                    continue;
                const Eigen::Index first = view.p0;
                const Eigen::Index count = view.n;
                const auto &phi = view.phi;
                rhs.resize(count, nch * kc);
                if (d.meta)
                    for (auto &r : rhs_tau)
                        r.resize(count, nch * kc);
                ca.resize(count), cb.resize(count);
                ua.resize(count), ub.resize(count);
                tva.resize(count, 3), tvb.resize(count, 3);
                if (d.gga)
                {
                    dga_m.resize(count, 3);
                    dgb_m.resize(count, 3);
                }
                for (std::size_t t = 0; t < k; ++t)
                {
                    if (view.cols)
                    {
                        Da_sub = sym_a[t](*view.cols, *view.cols);
                        Db_sub = sym_b[t](*view.cols, *view.cols);
                    }
                    const Eigen::MatrixXd &Dam = view.cols ? Da_sub : sym_a[t];
                    const Eigen::MatrixXd &Dbm = view.cols ? Db_sub : sym_b[t];
                    phiDa.noalias() = phi * Dam;
                    phiDb.noalias() = phi * Dbm;
                    dra_v = phi.cwiseProduct(phiDa).rowwise().sum();
                    drb_v = phi.cwiseProduct(phiDb).rowwise().sum();
                    if (d.gga)
                    {
                        for (int q = 0; q < 3; ++q)
                        {
                            dga_m.col(q) = 2.0 * view.grad[q].cwiseProduct(phiDa).rowwise().sum();
                            dgb_m.col(q) = 2.0 * view.grad[q].cwiseProduct(phiDb).rowwise().sum();
                        }
                    }
                    if (d.meta)
                    {
                        dta_v = Eigen::VectorXd::Zero(count);
                        dtb_v = Eigen::VectorXd::Zero(count);
                        for (int q = 0; q < 3; ++q)
                        {
                            gDa.noalias() = view.grad[q] * Dam;
                            gDb.noalias() = view.grad[q] * Dbm;
                            dta_v.noalias() += 0.5 * view.grad[q].cwiseProduct(gDa).rowwise().sum();
                            dtb_v.noalias() += 0.5 * view.grad[q].cwiseProduct(gDb).rowwise().sum();
                        }
                    }
                    for (Eigen::Index local = 0; local < count; ++local)
                    {
                        const Eigen::Index p = first + local;
                        const std::size_t i = static_cast<std::size_t>(p);
                        const double w = d.weights(p);
                        const double dra = dra_v(local), drb = drb_v(local);
                        const double rr_aa = d.rr[3 * i], rr_ab = d.rr[3 * i + 1], rr_bb = d.rr[3 * i + 2];
                        if (!d.gga)
                        {
                            ca(local) = w * (rr_aa * dra + rr_ab * drb);
                            cb(local) = w * (rr_ab * dra + rr_bb * drb);
                            continue;
                        }
                        const Eigen::Vector3d gra{ga.grad_x(p), ga.grad_y(p), ga.grad_z(p)};
                        const Eigen::Vector3d grb{gb.grad_x(p), gb.grad_y(p), gb.grad_z(p)};
                        const Eigen::Vector3d dga{dga_m(local, 0), dga_m(local, 1), dga_m(local, 2)};
                        const Eigen::Vector3d dgb{dgb_m(local, 0), dgb_m(local, 1), dgb_m(local, 2)};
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
                            const double dta = dta_v(local), dtb = dtb_v(local);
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
                    auto ra = rhs.middleCols(static_cast<Eigen::Index>(2 * t) * kc, kc);
                    auto rb = rhs.middleCols(static_cast<Eigen::Index>(2 * t + 1) * kc, kc);
                    ra = 0.5 * (phi.array().colwise() * ca.array()).matrix();
                    rb = 0.5 * (phi.array().colwise() * cb.array()).matrix();
                    if (d.gga)
                    {
                        const auto &gx = view.grad[0], &gy = view.grad[1], &gz = view.grad[2];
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
                        const auto &g = view.grad;
                        for (int q = 0; q < 3; ++q)
                        {
                            rhs_tau[q].middleCols(static_cast<Eigen::Index>(2 * t) * kc, kc) =
                                (g[q].array().colwise() * ua.array()).matrix();
                            rhs_tau[q].middleCols(static_cast<Eigen::Index>(2 * t + 1) * kc, kc) =
                                (g[q].array().colwise() * ub.array()).matrix();
                        }
                    }
                }
                add_block_product(partial[bin], view, nbasis, nch, product, phi.transpose() * rhs);
                if (d.meta)
                    for (int q = 0; q < 3; ++q)
                        add_block_product(partial[bin], view, nbasis, nch, product,
                                          view.grad[q].transpose() * rhs_tau[q]);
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

    std::expected<KSXCNuclearTerms, std::string> ks_xc_nuclear_terms(
        const MolecularGrid &grid, const AOGridEvaluation &ao, const AOGridHessian &aoh, const AOGridThird *ao3,
        const std::vector<int> &ao_atom, std::size_t natoms, const std::vector<Eigen::MatrixXd> &P,
        const XC::Functional &x, const XC::Functional &c)
    {
        const Eigen::Index n = ao.npoints(), nb = ao.nbasis();
        const Eigen::Index ncoord = static_cast<Eigen::Index>(3 * natoms);
        const int ns = static_cast<int>(P.size());
        const auto fail = [](const std::string &e) { return std::unexpected("KS XC Hessian terms: " + e); };
        if (ns != 1 && ns != 2)
            return fail("one density (RKS) or two (UKS)");
        const XC::Spin spin = ns == 2 ? XC::Spin::Polarized : XC::Spin::Unpolarized;
        // A combined XC entry carries its correlation in the exchange slot.
        std::vector<const XC::Functional *> parts{&x};
        if (!x.is_combined_exchange_correlation())
            parts.push_back(&c);
        bool gga = false;
        for (const auto *f : parts)
        {
            if (f->is_meta_gga_like() || (!f->is_gga_like() && !f->is_lda_like()))
                return fail("LDA or GGA only");
            if (f->spin() != spin)
                return fail(ns == 2 ? "UKS needs polarized functionals" : "RKS needs unpolarized functionals");
            gga = gga || f->is_gga_like();
        }
        bool dims = grid.points.rows() == n && static_cast<Eigen::Index>(ao_atom.size()) == nb && aoh.npoints() == n &&
                    aoh.nbasis() == nb && n <= std::numeric_limits<int>::max() &&
                    (!gga || (ao3 && ao3->d[0].rows() == n && ao3->d[0].cols() == nb));
        for (const auto &Ps : P)
            dims = dims && Ps.rows() == nb && Ps.cols() == nb;
        if (!dims)
            return fail("inconsistent grid, AO or density arguments");

        const Eigen::MatrixXd *G[3] = {&ao.grad_x, &ao.grad_y, &ao.grad_z};
        const Eigen::MatrixXd *H2[3][3] = {{&aoh.h_xx, &aoh.h_xy, &aoh.h_xz},
                                           {&aoh.h_xy, &aoh.h_yy, &aoh.h_yz},
                                           {&aoh.h_xz, &aoh.h_yz, &aoh.h_zz}};
        const auto rowsum = [](const Eigen::MatrixXd &A, const Eigen::MatrixXd &B) -> Eigen::VectorXd
        { return A.cwiseProduct(B).rowwise().sum(); };

        // Per channel s: φP_s, (∂_k φ) P_s and ∇ρ_s.
        std::vector<Eigen::MatrixXd> phiP(ns), grad(ns, Eigen::MatrixXd::Zero(n, 3));
        std::vector<std::array<Eigen::MatrixXd, 3>> gP(ns);
        std::vector<double> rv(static_cast<std::size_t>(ns * n));
        for (int s = 0; s < ns; ++s)
        {
            phiP[s] = ao.values * P[s];
            const Eigen::VectorXd rho = rowsum(ao.values, phiP[s]);
            for (Eigen::Index p = 0; p < n; ++p)
                rv[static_cast<std::size_t>(ns * p + s)] = rho(p);
            if (gga)
                for (int k = 0; k < 3; ++k)
                {
                    gP[s][static_cast<std::size_t>(k)] = (*G[k]) * P[s];
                    grad[s].col(k) = 2.0 * rowsum(*G[k], phiP[s]);
                }
        }
        // The σ variables in libxc's order: RKS σ = ∇ρ·∇ρ; UKS σ_αα, σ_αβ, σ_ββ.
        // pair[c] are the two channels of σ_c, and σ of channels (s, t) is s + t.
        const int nsig = gga ? (ns == 1 ? 1 : 3) : 0, nrr = ns == 1 ? 1 : 3, nss = nsig * (nsig + 1) / 2;
        const std::array<std::array<int, 2>, 3> pair = {{{0, 0}, {0, 1}, {1, 1}}};
        std::vector<double> sv(static_cast<std::size_t>(nsig * n));
        for (int cs = 0; cs < nsig; ++cs)
            for (Eigen::Index p = 0; p < n; ++p)
                sv[static_cast<std::size_t>(nsig * p + cs)] =
                    grad[pair[cs][0]].row(p).dot(grad[pair[cs][1]].row(p));

        // Every part's derivatives, summed: v_ρ, v_σ, f_ρρ, f_ρσ, f_σσ.
        const std::size_t un = static_cast<std::size_t>(n);
        std::vector<double> vr(ns * un, 0.0), vs(nsig * un, 0.0), rr(nrr * un, 0.0), rs(ns * nsig * un, 0.0),
            ss(nss * un, 0.0);
        const auto add = [](std::vector<double> &into, const std::vector<double> &from)
        {
            if (from.size() != into.size())
                return false;
            for (std::size_t k = 0; k < into.size(); ++k)
                into[k] += from[k];
            return true;
        };
        const int ni = static_cast<int>(n);
        for (const auto *f : parts)
        {
            std::vector<double> exc, v1, v2, f1, f2, f3;
            bool ok;
            if (f->is_gga_like())
            {
                for (auto r : {f->evaluate_gga_exc_vxc(rv, sv, ni, exc, v1, v2), f->evaluate_gga_fxc(rv, sv, ni, f1, f2, f3)})
                    if (!r)
                        return fail(r.error());
                ok = add(vr, v1) && add(vs, v2) && add(rr, f1) && add(rs, f2) && add(ss, f3);
            }
            else
            {
                for (auto r : {f->evaluate_lda_exc_vxc(rv, ni, exc, v1), f->evaluate_lda_fxc(rv, ni, f1)})
                    if (!r)
                        return fail(r.error());
                ok = add(vr, v1) && add(rr, f1);
            }
            if (!ok)
                return fail("unexpected libxc output size from " + f->name());
        }

        // Weighted: a_s = w v_ρs; M_st = w ∂²(Σ_c v_σc σ_c)/∂∇ρ_s∂∇ρ_t, so that
        // b_s = w ∂E/∂∇ρ_s = Σ_t M_st ∇ρ_t; and the kernel F over the variables
        // (ρ_0 … ρ_{ns−1}, σ_0 … σ_{nsig−1}).
        const auto weighted = [&](const std::vector<double> &v, int stride, int k)
        {
            Eigen::VectorXd out(n);
            for (Eigen::Index p = 0; p < n; ++p)
                out(p) = grid.points(p, 3) * v[static_cast<std::size_t>(stride * p + k)];
            return out;
        };
        const auto sig = [ns](int s, int t) { return ns == 1 ? 0 : s + t; };
        std::vector<Eigen::VectorXd> a(ns);
        std::vector<std::vector<Eigen::VectorXd>> Mst(ns, std::vector<Eigen::VectorXd>(ns));
        for (int s = 0; s < ns; ++s)
        {
            a[s] = weighted(vr, ns, s);
            if (gga)
                for (int t = 0; t < ns; ++t)
                    Mst[s][t] = (s == t ? 2.0 : 1.0) * weighted(vs, nsig, sig(s, t));
        }
        const int nvar = ns + nsig;
        std::vector<std::vector<Eigen::VectorXd>> F(nvar, std::vector<Eigen::VectorXd>(nvar));
        for (int i = 0; i < nvar; ++i)
            for (int j = 0; j < nvar; ++j)
            {
                if (i < ns && j < ns)
                    F[i][j] = weighted(rr, nrr, ns == 1 ? 0 : i + j);
                else if (i < ns || j < ns)
                {
                    const int r = std::min(i, j), cs = std::max(i, j) - ns;
                    F[i][j] = weighted(rs, ns * nsig, r * nsig + cs);
                }
                else
                {
                    const int c1 = std::min(i, j) - ns, c2 = std::max(i, j) - ns;
                    F[i][j] = weighted(ss, nss, c1 * nsig - c1 * (c1 - 1) / 2 + (c2 - c1));
                }
            }
        std::vector<Eigen::MatrixXd> b(ns, Eigen::MatrixXd::Zero(n, 3));
        if (gga)
            for (int s = 0; s < ns; ++s)
                for (int t = 0; t < ns; ++t)
                    b[s] += Mst[s][t].asDiagonal() * grad[t];

        std::vector<std::vector<Eigen::Index>> cols(natoms);
        for (Eigen::Index mu = 0; mu < nb; ++mu)
            cols[static_cast<std::size_t>(ao_atom[static_cast<std::size_t>(mu)])].push_back(mu);

        // Slice only atom A's active columns (n x |cols[A]|) instead of
        // allocating zero-padded n x nb matrices.
        const auto slice_cols = [&](const Eigen::MatrixXd &M, std::size_t A)
        {
            const auto &ca = cols[A];
            Eigen::MatrixXd out(M.rows(), static_cast<Eigen::Index>(ca.size()));
            for (std::size_t i = 0; i < ca.size(); ++i)
                out.col(static_cast<Eigen::Index>(i)) = M.col(ca[i]);
            return out;
        };
        const auto slice_rows = [&](const Eigen::MatrixXd &M, std::size_t A)
        {
            const auto &ca = cols[A];
            Eigen::MatrixXd out(static_cast<Eigen::Index>(ca.size()), M.cols());
            for (std::size_t i = 0; i < ca.size(); ++i)
                out.row(static_cast<Eigen::Index>(i)) = M.row(ca[i]);
            return out;
        };

        // Per coordinate x = (A, q) and channel s: ρ_s^x = −2 Σ_{μ∈A} ∂_q φ_μ (φP_s)_μ
        // and, GGA, ∇_k ρ_s^x = −2 Σ_{μ∈A} [∂_k∂_q φ_μ (φP_s)_μ + ∂_q φ_μ (∂_k φ P_s)_μ];
        // σ_c^x = ∇ρ_s·∇ρ_t^x + ∇ρ_t·∇ρ_s^x for σ_c of channels (s, t).
        std::vector<Eigen::MatrixXd> Q(nvar, Eigen::MatrixXd::Zero(n, ncoord));
        std::vector<std::array<Eigen::MatrixXd, 3>> GR(ns);
        for (int s = 0; s < ns; ++s)
        {
            for (auto &m : GR[s])
                m = Eigen::MatrixXd::Zero(n, gga ? ncoord : 0);
            for (std::size_t A = 0; A < natoms; ++A)
            {
                const auto &ca = cols[A];
                if (ca.empty())
                    continue;
                for (int q = 0; q < 3; ++q)
                {
                    const Eigen::Index xi = static_cast<Eigen::Index>(3 * A + static_cast<std::size_t>(q));
                    Eigen::VectorXd qsum = Eigen::VectorXd::Zero(n);
                    for (const Eigen::Index mu : ca)
                        qsum.noalias() += G[q]->col(mu).cwiseProduct(phiP[s].col(mu));
                    Q[s].col(xi) = -2.0 * qsum;
                    if (gga)
                        for (int k = 0; k < 3; ++k)
                        {
                            Eigen::VectorXd gsum = Eigen::VectorXd::Zero(n);
                            for (const Eigen::Index mu : ca)
                                gsum.noalias() += H2[k][q]->col(mu).cwiseProduct(phiP[s].col(mu)) +
                                                  G[q]->col(mu).cwiseProduct(gP[s][static_cast<std::size_t>(k)].col(mu));
                            GR[s][static_cast<std::size_t>(k)].col(xi) = -2.0 * gsum;
                        }
                }
            }
        }
        for (int cs = 0; cs < nsig; ++cs)
            for (int k = 0; k < 3; ++k)
            {
                const int s = pair[cs][0], t = pair[cs][1];
                Q[ns + cs] += grad[s].col(k).asDiagonal() * GR[t][static_cast<std::size_t>(k)] +
                              grad[t].col(k).asDiagonal() * GR[s][static_cast<std::size_t>(k)];
            }

        // Second-derivative terms: Σ_ij ∫ Q_i F_ij Q_j, plus, GGA, Σ_st ∫ ∇ρ_s^x M_st ∇ρ_t^y.
        // W_i = Σ_j F_ij Q_j is also the density response of V^x below.
        std::vector<Eigen::MatrixXd> W(nvar, Eigen::MatrixXd::Zero(n, ncoord));
        KSXCNuclearTerms out;
        out.hessian = Eigen::MatrixXd::Zero(ncoord, ncoord);
        for (int i = 0; i < nvar; ++i)
        {
            for (int j = 0; j < nvar; ++j)
                W[i] += F[i][j].asDiagonal() * Q[j];
            out.hessian += Q[i].transpose() * W[i];
        }
        if (gga)
            for (int s = 0; s < ns; ++s)
                for (int t = 0; t < ns; ++t)
                    for (int k = 0; k < 3; ++k)
                        out.hessian += GR[s][static_cast<std::size_t>(k)].transpose() * Mst[s][t].asDiagonal() *
                                       GR[t][static_cast<std::size_t>(k)];

        // ∫ [a_s ρ_s^{xy} + b_s·∇ρ_s^{xy}] per channel, x = (A, p), y = (B, q):
        //   one atom, A = B:  2 Σ_{μ∈A} [(a ∂_p∂_q φ + b·∇∂_p∂_q φ)_μ (φP)_μ + ∂_p∂_q φ_μ (b·∇φ P)_μ]
        //   across atoms:     2 Σ_{μ∈A} [(a ∂_p φ + b·∇∂_p φ)_μ (∂_q φ_B P)_μ + ∂_p φ_μ (b·∇∂_q φ_B P)_μ]
        // with φ_B the AOs of atom B and b·∇X = Σ_k b_k ∘ ∂_k X (rows scaled).
        // V^x_s: the AO motion, −(B + Bᵀ) with
        //   B = [(a ∂_q φ + b·∇∂_q φ)]_Aᵀ φ + [∂_q φ]_Aᵀ (b·∇φ),
        // and the density response φᵀ diag(δa_s) φ + M + Mᵀ, M = Σ_k φᵀ diag(δb_sk) ∂_k φ,
        //   δa_s = W_s,  δb_sk = Σ_c W_σc ∂σ_c/∂(∂_kρ_s) + Σ_t M_st ∂_k ρ_t^x.
        out.fock.resize(static_cast<std::size_t>(ns * ncoord));
        for (int s = 0; s < ns; ++s)
        {
            const Eigen::VectorXd &u = a[s];
            const Eigen::MatrixXd &g = b[s];
            const auto g_dot = [&](const std::array<const Eigen::MatrixXd *, 3> &d)
            {
                Eigen::MatrixXd r = Eigen::MatrixXd::Zero(n, nb);
                for (int k = 0; k < 3; ++k)
                    r += g.col(k).asDiagonal() * (*d[static_cast<std::size_t>(k)]);
                return r;
            };
            const auto g_dot_slice = [&](const std::array<const Eigen::MatrixXd *, 3> &d, std::size_t A)
            {
                const auto &ca = cols[A];
                Eigen::MatrixXd r = Eigen::MatrixXd::Zero(n, static_cast<Eigen::Index>(ca.size()));
                for (int k = 0; k < 3; ++k)
                    for (std::size_t i = 0; i < ca.size(); ++i)
                        r.col(static_cast<Eigen::Index>(i)).noalias() += g.col(k).cwiseProduct(d[static_cast<std::size_t>(k)]->col(ca[i]));
                return r;
            };
            const auto &gPs = gP[s];
            const Eigen::MatrixXd gphiP = gga ? Eigen::MatrixXd(g_dot({&gPs[0], &gPs[1], &gPs[2]})) : Eigen::MatrixXd();
            std::vector<Eigen::MatrixXd> GPy(static_cast<std::size_t>(ncoord)), HPy(static_cast<std::size_t>(ncoord));
            for (std::size_t B = 0; B < natoms; ++B)
            {
                if (cols[B].empty())
                    continue;
                const Eigen::MatrixXd P_B = slice_rows(P[s], B);
                for (int q = 0; q < 3; ++q)
                {
                    const std::size_t yi = 3 * B + static_cast<std::size_t>(q);
                    GPy[yi].noalias() = slice_cols(*G[q], B) * P_B;
                    if (gga)
                        HPy[yi].noalias() = g_dot_slice({H2[0][q], H2[1][q], H2[2][q]}, B) * P_B;
                }
            }
            for (std::size_t A = 0; A < natoms; ++A)
            {
                const auto &ca = cols[A];
                if (ca.empty())
                    continue;
                const Eigen::MatrixXd phiP_A = slice_cols(phiP[s], A);
                const Eigen::MatrixXd gphiP_A = gga ? slice_cols(gphiP, A) : Eigen::MatrixXd();
                for (int p = 0; p < 3; ++p)
                {
                    const Eigen::Index xi = static_cast<Eigen::Index>(3 * A + static_cast<std::size_t>(p));
                    const Eigen::MatrixXd Gp_A = slice_cols(*G[p], A);
                    Eigen::MatrixXd X_A = u.asDiagonal() * Gp_A;
                    if (gga)
                        X_A += g_dot_slice({H2[0][p], H2[1][p], H2[2][p]}, A);
                    for (Eigen::Index yj = 0; yj < ncoord; ++yj)
                    {
                        if (GPy[static_cast<std::size_t>(yj)].size() == 0)
                            continue;
                        double v = 0.0;
                        for (std::size_t i = 0; i < ca.size(); ++i)
                        {
                            const Eigen::Index ci = static_cast<Eigen::Index>(i);
                            const Eigen::Index mu = ca[i];
                            v += X_A.col(ci).dot(GPy[static_cast<std::size_t>(yj)].col(mu));
                            if (gga)
                                v += Gp_A.col(ci).dot(HPy[static_cast<std::size_t>(yj)].col(mu));
                        }
                        out.hessian(xi, yj) += 2.0 * v;
                    }
                    for (int q = 0; q < 3; ++q)
                    {
                        const Eigen::MatrixXd Hpq_A = slice_cols(*H2[p][q], A);
                        Eigen::MatrixXd Y_A = u.asDiagonal() * Hpq_A;
                        double v = 0.0;
                        if (gga)
                        {
                            Y_A += g_dot_slice({&ao3->at(0, p, q), &ao3->at(1, p, q), &ao3->at(2, p, q)}, A);
                            v += Hpq_A.cwiseProduct(gphiP_A).sum();
                        }
                        v += Y_A.cwiseProduct(phiP_A).sum();
                        out.hessian(xi, static_cast<Eigen::Index>(3 * A + static_cast<std::size_t>(q))) += 2.0 * v;
                    }
                }
            }

            const Eigen::MatrixXd gphi = gga ? Eigen::MatrixXd(g_dot({G[0], G[1], G[2]})) : Eigen::MatrixXd();
            for (std::size_t A = 0; A < natoms; ++A)
            {
                const auto &ca = cols[A];
                for (int q = 0; q < 3; ++q)
                {
                    const std::size_t xi = 3 * A + static_cast<std::size_t>(q);
                    const Eigen::Index xc = static_cast<Eigen::Index>(xi);
                    Eigen::MatrixXd V = ao.values.transpose() * W[s].col(xc).asDiagonal() * ao.values;
                    if (!ca.empty())
                    {
                        const Eigen::MatrixXd Gq_A = slice_cols(*G[q], A);
                        Eigen::MatrixXd Xq_A = u.asDiagonal() * Gq_A;
                        if (gga)
                            Xq_A += g_dot_slice({H2[0][q], H2[1][q], H2[2][q]}, A);
                        Eigen::MatrixXd Bm_A = Xq_A.transpose() * ao.values;
                        if (gga)
                            Bm_A.noalias() += Gq_A.transpose() * gphi;
                        for (std::size_t i = 0; i < ca.size(); ++i)
                        {
                            const Eigen::Index ci = static_cast<Eigen::Index>(i);
                            const Eigen::Index mu = ca[i];
                            V.row(mu) -= Bm_A.row(ci);
                            V.col(mu) -= Bm_A.row(ci).transpose();
                        }
                    }
                    if (gga)
                    {
                        Eigen::MatrixXd M = Eigen::MatrixXd::Zero(nb, nb);
                        for (int k = 0; k < 3; ++k)
                        {
                            Eigen::VectorXd db = Eigen::VectorXd::Zero(n);
                            for (int cs = 0; cs < nsig; ++cs)
                            {
                                const int c1 = pair[cs][0], c2 = pair[cs][1];
                                if (s == c1)
                                    db += W[ns + cs].col(xc).cwiseProduct(grad[c2].col(k));
                                if (s == c2)
                                    db += W[ns + cs].col(xc).cwiseProduct(grad[c1].col(k));
                            }
                            for (int t = 0; t < ns; ++t)
                                db += Mst[s][t].cwiseProduct(GR[t][static_cast<std::size_t>(k)].col(xc));
                            M.noalias() += ao.values.transpose() * db.asDiagonal() * (*G[k]);
                        }
                        V += M + M.transpose();
                    }
                    out.fock[static_cast<std::size_t>(ns) * xi + static_cast<std::size_t>(s)] = std::move(V);
                }
            }
        }
        return out;
    }

    template <class AOGrid>
    std::expected<KSXCNuclearTerms, std::string> ks_xc_nuclear_terms(
        const MolecularGrid &grid, const AOGrid &ao, const HartreeFock::Basis &basis, const std::vector<int> &ao_atom,
        std::size_t natoms, const std::vector<Eigen::MatrixXd> &P, const XC::Functional &x, const XC::Functional &c)
    {
        const Eigen::Index nb = ao.nbasis(), ncoord = static_cast<Eigen::Index>(3 * natoms);
        const std::size_t ns = P.size(), nfock = ns * static_cast<std::size_t>(ncoord);
        if (grid.points.rows() != ao.npoints() || static_cast<Eigen::Index>(ao_atom.size()) != nb ||
            static_cast<Eigen::Index>(basis.nbasis()) != nb)
            return std::unexpected("KS XC Hessian terms: inconsistent grid, AO or basis arguments");
        // The kernel decides LDA/GGA itself; the AO third derivatives are needed
        // whenever either part is a GGA (as the dense caller did).
        const bool gga = x.is_gga_like() || c.is_gga_like();

        const Eigen::Index nblocks = ao.nblocks();
        const double per_bin = 8.0 * (static_cast<double>(nfock) * static_cast<double>(nb) * static_cast<double>(nb) +
                                      static_cast<double>(ncoord) * static_cast<double>(ncoord));
        const Eigen::Index nbins = fixed_bin_count(per_bin, nblocks);
        const Eigen::Index blocks_per_bin = (nblocks + nbins - 1) / nbins;
        std::vector<KSXCNuclearTerms> bins(static_cast<std::size_t>(nbins));
        std::vector<std::string> err(static_cast<std::size_t>(nbins));

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (Eigen::Index bin = 0; bin < nbins; ++bin)
        {
            KSXCNuclearTerms &acc = bins[static_cast<std::size_t>(bin)];
            std::string &e = err[static_cast<std::size_t>(bin)];
            acc.hessian = Eigen::MatrixXd::Zero(ncoord, ncoord);
            acc.fock.assign(nfock, Eigen::MatrixXd::Zero(nb, nb));
            MolecularGrid block_grid;
            AOGridEvaluation local;
            std::vector<int> atom_local;
            std::vector<Eigen::MatrixXd> P_local(ns);
            const Eigen::Index b_end = std::min(nblocks, (bin + 1) * blocks_per_bin);
            for (Eigen::Index b = bin * blocks_per_bin; b < b_end && e.empty(); ++b)
            {
                // A screened block works on its kept AOs only (blk.cols); the
                // other AOs are below kAOScreenTolerance on every point of it.
                const AOBlockView blk = ao.block(b);
                block_grid.points = grid.points.middleRows(blk.p0, blk.n);
                local.values = blk.phi;
                local.grad_x = blk.grad[0];
                local.grad_y = blk.grad[1];
                local.grad_z = blk.grad[2];
                auto aoh = evaluate_ao_hessian_on_grid(basis, block_grid, blk.cols);
                if (!aoh)
                {
                    e = "KS XC Hessian terms: AO Hessian failed: " + aoh.error();
                    break;
                }
                std::optional<AOGridThird> ao3;
                if (gga)
                {
                    auto t = evaluate_ao_third_derivatives_on_grid(basis, block_grid, blk.cols);
                    if (!t)
                    {
                        e = "KS XC Hessian terms: AO third derivatives failed: " + t.error();
                        break;
                    }
                    ao3 = std::move(*t);
                }
                if (blk.cols)
                {
                    atom_local.resize(blk.cols->size());
                    for (std::size_t j = 0; j < blk.cols->size(); ++j)
                        atom_local[j] = ao_atom[static_cast<std::size_t>((*blk.cols)[j])];
                    for (std::size_t s = 0; s < ns; ++s)
                        P_local[s] = P[s](*blk.cols, *blk.cols);
                }
                const std::vector<int> &atoms = blk.cols ? atom_local : ao_atom;
                const std::vector<Eigen::MatrixXd> &Ps = blk.cols ? P_local : P;
                auto t = ks_xc_nuclear_terms(block_grid, local, *aoh, ao3 ? &*ao3 : nullptr, atoms, natoms, Ps, x, c);
                if (!t)
                {
                    e = t.error();
                    break;
                }
                acc.hessian += t->hessian;
                for (std::size_t k = 0; k < nfock; ++k)
                {
                    if (blk.cols)
                        acc.fock[k](*blk.cols, *blk.cols) += t->fock[k];
                    else
                        acc.fock[k] += t->fock[k];
                }
            }
        }

        KSXCNuclearTerms out;
        out.hessian = Eigen::MatrixXd::Zero(ncoord, ncoord);
        out.fock.assign(nfock, Eigen::MatrixXd::Zero(nb, nb));
        for (Eigen::Index bin = 0; bin < nbins; ++bin)
        {
            const auto i = static_cast<std::size_t>(bin);
            if (!err[i].empty())
                return std::unexpected(err[i]);
            out.hessian += bins[i].hessian;
            for (std::size_t k = 0; k < nfock; ++k)
                out.fock[k] += bins[i].fock[k];
        }
        return out;
    }

    template std::expected<KSXCNuclearTerms, std::string> ks_xc_nuclear_terms<ScreenedAOGrid>(
        const MolecularGrid &, const ScreenedAOGrid &, const HartreeFock::Basis &, const std::vector<int> &,
        std::size_t, const std::vector<Eigen::MatrixXd> &, const XC::Functional &, const XC::Functional &);
    template std::expected<KSXCNuclearTerms, std::string> ks_xc_nuclear_terms<AOGridEvaluation>(
        const MolecularGrid &, const AOGridEvaluation &, const HartreeFock::Basis &, const std::vector<int> &,
        std::size_t, const std::vector<Eigen::MatrixXd> &, const XC::Functional &, const XC::Functional &);

} // namespace DFT
