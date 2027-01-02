#include "udh_xc_ii.h"
#include "udh_xc_ii_gga_detail.h"
#include "dft_gradient.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace DFT::Gradient
{
    namespace
    {
        using M=Eigen::MatrixXd;
        using detail::SpinGradients;
        bool symmetric(const M &m,Eigen::Index n)
        { return m.rows()==n && m.cols()==n && m.allFinite() &&
            (m-m.transpose()).cwiseAbs().maxCoeff()<=1e-12*(1+m.cwiseAbs().maxCoeff()); }
        bool gga(const XC::Functional &f)
        { return f.is_gga_like() && f.spin()==XC::Spin::Polarized && (f.flags() & XC_FLAGS_HAVE_VXC) && (f.flags() & XC_FLAGS_HAVE_FXC); }
        Eigen::Vector3d grad(const DensityChannelOnGrid &d,Eigen::Index p)
        { return {d.grad_x(p),d.grad_y(p),d.grad_z(p)}; }
        bool finite(const DensityChannelOnGrid &d)
        { return d.rho.allFinite() && d.grad_x.allFinite() && d.grad_y.allFinite() && d.grad_z.allFinite(); }
        // Spatial derivative of grad(rho) when an owner point moves:
        // H_rho[k,q]=2(phi_kq^T D phi + phi_k^T D phi_q).
        Eigen::Vector3d spatial_column(const M &d,const AOGridEvaluation &ao,
            const AOGridHessian &h,Eigen::Index p,int q)
        {
            const std::array<const M*,3> g{&ao.grad_x,&ao.grad_y,&ao.grad_z};
            const std::array<std::array<const M*,3>,3> hm{{
                {&h.h_xx,&h.h_xy,&h.h_xz},{&h.h_xy,&h.h_yy,&h.h_yz},{&h.h_xz,&h.h_yz,&h.h_zz}}};
            const Eigen::VectorXd dphi=d*ao.values.row(p).transpose();
            const Eigen::VectorXd dg=d*g[q]->row(p).transpose();
            Eigen::Vector3d out;
            for(int k=0;k<3;++k) out(k)=2*(hm[k][q]->row(p).dot(dphi)+g[k]->row(p).dot(dg));
            return out;
        }
    }

    std::expected<UDHCompleteXCIIGradient,std::string>
    build_udh_gga_complete_xc_ii_gradient(const UDHGGAXCIIInputs &inputs)
    {
        const auto &in=inputs.fixed;
        if(!in.molecule || !in.basis || !in.molecular_grid || !in.ao_grid ||
            !in.exchange_functional || !in.correlation_functional)
            return std::unexpected("UDH U8b XC-II: missing input snapshot/Hessian.");
        const auto &x=*in.exchange_functional,&c=*in.correlation_functional;
        const bool combined=x.is_combined_exchange_correlation();
        if(!gga(x) || (!combined && !gga(c)))
            return std::unexpected("UDH U8b XC-II: requires polarized GGA vxc/fxc functionals.");
        const auto &mol=*in.molecule; const auto &grid=*in.molecular_grid;
        const auto &ao=*in.ao_grid;
        const auto np=ao.npoints(),nb=ao.nbasis();
        if(mol.natoms==0 || mol.natoms>static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            mol._standard.rows()!=static_cast<Eigen::Index>(mol.natoms) || mol._standard.cols()!=3 ||
            !mol._standard.allFinite() || mol.atomic_numbers.size()!=static_cast<Eigen::Index>(mol.natoms) ||
            (mol.atomic_numbers.array()<=0).any() || nb<=0 || in.basis->nbasis()!=static_cast<std::size_t>(nb) ||
            np<=0 || np>std::numeric_limits<int>::max()/6 || grid.points.rows()!=np || grid.points.cols()!=4 ||
            grid.owner.size()!=np || grid.atomic_weights.size()!=np || grid.partition_weights.size()!=np ||
            !grid.points.allFinite() || !grid.atomic_weights.allFinite() || !grid.partition_weights.allFinite())
            return std::unexpected("UDH U8b XC-II: invalid molecule, AO or grid dimensions/values.");
        if(!std::all_of(ao.buffer.begin(),ao.buffer.end(),[](double v){ return std::isfinite(v); }))
            return std::unexpected("UDH U8b XC-II: invalid AO values/gradients.");
        for(const auto *d:{&in.ground_density.alpha,&in.ground_density.beta,&in.relaxed_density.alpha,&in.relaxed_density.beta})
            if(!symmetric(*d,nb)) return std::unexpected("UDH U8b XC-II: densities must be finite symmetric spin AO matrices.");
        for(Eigen::Index p=0;p<np;++p)
        {
            const double expected=grid.atomic_weights(p)*grid.partition_weights(p);
            if(grid.owner(p)<0 || grid.owner(p)>=static_cast<int>(mol.natoms) ||
                grid.partition_weights(p)<0 || grid.partition_weights(p)>1 || !std::isfinite(expected) ||
                std::abs(grid.points(p,3)-expected)>1e-12*(1+std::abs(expected)))
                return std::unexpected("UDH U8b XC-II: inconsistent owner/partition/atomic weight metadata.");
        }
        const auto atoms=atom_bf_lists(mol,*in.basis);
        if(!atoms) return std::unexpected("UDH U8b XC-II: "+atoms.error());
        const auto ground=evaluate_density_on_grid(ao,in.ground_density.alpha,in.ground_density.beta);
        const auto difference=evaluate_density_on_grid(ao,in.relaxed_density.alpha,in.relaxed_density.beta);
        if(!ground || !difference) return std::unexpected("UDH U8b XC-II: density evaluation failed.");
        if(!finite(ground->alpha) || !finite(ground->beta) || !finite(difference->alpha) || !finite(difference->beta) ||
            ground->alpha.rho.minCoeff()<0 || ground->beta.rho.minCoeff()<0)
            return std::unexpected("UDH U8b XC-II: nonfinite fields or negative reference spin density.");
        std::vector<double> rho(2*np),sigma(3*np);
        for(Eigen::Index p=0;p<np;++p)
        {
            rho[2*p]=ground->alpha.rho(p); rho[2*p+1]=ground->beta.rho(p);
            const auto a=grad(ground->alpha,p),b=grad(ground->beta,p);
            sigma[3*p]=a.squaredNorm(); sigma[3*p+1]=a.dot(b); sigma[3*p+2]=b.squaredNorm();
        }
        for(double s:sigma) if(!std::isfinite(s)) return std::unexpected("UDH U8b XC-II: nonfinite sigma.");
        std::vector<double> exc,vr,vs,rr,rs,ss;
        const auto vx=x.evaluate_gga_exc_vxc(rho,sigma,static_cast<int>(np),exc,vr,vs);
        const auto fx=x.evaluate_gga_fxc(rho,sigma,static_cast<int>(np),rr,rs,ss);
        if(!vx) return std::unexpected("UDH U8b XC-II: "+vx.error());
        if(!fx) return std::unexpected("UDH U8b XC-II: "+fx.error());
        if(!combined)
        {
            std::vector<double> cr,cs,crr,crs,css;
            const auto cv=c.evaluate_gga_exc_vxc(rho,sigma,static_cast<int>(np),exc,cr,cs);
            const auto cf=c.evaluate_gga_fxc(rho,sigma,static_cast<int>(np),crr,crs,css);
            if(!cv) return std::unexpected("UDH U8b XC-II: "+cv.error());
            if(!cf) return std::unexpected("UDH U8b XC-II: "+cf.error());
            for(std::size_t k=0;k<vr.size();++k) vr[k]+=cr[k];
            for(std::size_t k=0;k<vs.size();++k) { vs[k]+=cs[k]; rr[k]+=crr[k]; }
            for(std::size_t k=0;k<rs.size();++k) { rs[k]+=crs[k]; ss[k]+=css[k]; }
        }
        for(const auto *a:{&vr,&vs,&rr,&rs,&ss}) for(double value:*a)
            if(!std::isfinite(value)) return std::unexpected("UDH U8b XC-II: nonfinite XC potential/kernel.");
        const std::array<const M*,2> pd{&in.ground_density.alpha,&in.ground_density.beta};
        const std::array<const M*,2> dd{&in.relaxed_density.alpha,&in.relaxed_density.beta};
        std::vector<int> ao_atom(static_cast<std::size_t>(nb), -1);
        for(std::size_t a=0;a<atoms->size();++a)
            for(int mu:(*atoms)[a]) ao_atom[static_cast<std::size_t>(mu)]=static_cast<int>(a);

        // Columns 3c..3c+2 of the block sum: c = 0 P side, 1 D side, 2 Becke
        // partition, 3 point translation. Screened BLAS-3 per block, fixed-bin
        // OpenMP reduction for bitwise thread-count invariance.
        constexpr int hidx[3][3]={{0,1,2},{1,3,4},{2,4,5}};
        const Eigen::Index nblocks=ao.nblocks();
        const Eigen::Index nbins=fixed_bin_count(8.0*static_cast<double>(mol.natoms)*12.0,nblocks);
        const Eigen::Index blocks_per_bin=(nblocks+nbins-1)/nbins;
        std::vector<M> bins(static_cast<std::size_t>(nbins),M::Zero(static_cast<Eigen::Index>(mol.natoms),12));
        std::vector<std::string> err_bin(static_cast<std::size_t>(nbins));

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic,1)
#endif
        for(Eigen::Index bin=0;bin<nbins;++bin)
        {
            M &lg=bins[static_cast<std::size_t>(bin)];
            MolecularGrid block_grid;
            std::array<M,2> P_sub,D_sub,phiP,phiD;
            std::array<std::array<M,3>,2> gP,gD;
            M Ep,Ed,Ap,Ad;
            const Eigen::Index b_end=std::min(nblocks,(bin+1)*blocks_per_bin);
            for(Eigen::Index b=bin*blocks_per_bin;b<b_end && err_bin[static_cast<std::size_t>(bin)].empty();++b)
            {
                const AOBlockView blk=ao.block(b);
                const Eigen::Index p0=blk.p0, n=blk.n;
                if(n==0) continue;
                const bool has_cols=(blk.cols && !blk.cols->empty());
                const Eigen::Index nc=blk.cols?static_cast<Eigen::Index>(blk.cols->size()):nb;

                std::array<Eigen::VectorXd,2> wp_rho,wd_rho;
                std::array<std::array<Eigen::VectorXd,3>,2> wp_grad,wd_grad;
                for(int spin=0;spin<2;++spin)
                {
                    wp_rho[spin]=Eigen::VectorXd::Zero(n);
                    wd_rho[spin]=Eigen::VectorXd::Zero(n);
                    for(int g=0;g<3;++g)
                    {
                        wp_grad[spin][g]=Eigen::VectorXd::Zero(n);
                        wd_grad[spin][g]=Eigen::VectorXd::Zero(n);
                    }
                }
                for(Eigen::Index l=0;l<n;++l)
                {
                    const Eigen::Index p=p0+l;
                    if(grid.atomic_weights(p)==0.0) continue;
                    SpinGradients u,v;
                    u.col(0)=grad(ground->alpha,p); u.col(1)=grad(ground->beta,p);
                    v.col(0)=grad(difference->alpha,p); v.col(1)=grad(difference->beta,p);
                    detail::GGA5 fy; fy<<vr[static_cast<std::size_t>(2*p)],vr[static_cast<std::size_t>(2*p+1)],
                        vs[static_cast<std::size_t>(3*p)],vs[static_cast<std::size_t>(3*p+1)],vs[static_cast<std::size_t>(3*p+2)];
                    const auto h=detail::unpack_udh_gga_kernel(
                        rr.data()+3*p,rs.data()+6*p,ss.data()+6*p);
                    const auto q=detail::udh_gga_xc_ii_partials({difference->alpha.rho(p),difference->beta.rho(p)},u,v,fy,h);
                    const double weight=grid.points(p,3);
                    for(int spin=0;spin<2;++spin)
                    {
                        wp_rho[spin](l)=weight*q.p_rho(spin);
                        wd_rho[spin](l)=weight*q.d_rho(spin);
                        for(int g=0;g<3;++g)
                        {
                            wp_grad[spin][g](l)=weight*q.p_gradient(g,spin);
                            wd_grad[spin][g](l)=weight*q.d_gradient(g,spin);
                        }
                    }
                    if(q.scalar!=0.0)
                    {
                        const auto partition=becke_partition_owner_derivatives(grid,mol,p);
                        if(!partition) { err_bin[static_cast<std::size_t>(bin)]=partition.error(); break; }
                        lg.middleCols(6,3)+=(grid.atomic_weights(p)*q.scalar)*(*partition);
                    }
                    const int own=grid.owner(p);
                    for(int k=0;k<3;++k)
                        for(int spin=0;spin<2;++spin)
                            lg(own,9+k)+=weight*(q.p_rho(spin)*u(k,spin)+q.d_rho(spin)*v(k,spin));
                }
                if(!err_bin[static_cast<std::size_t>(bin)].empty()) break;
                if(nc==0) continue;

                block_grid.points=grid.points.middleRows(p0,n);
                auto hess=evaluate_ao_hessian_on_grid(*in.basis,block_grid,blk.cols);
                if(!hess) { err_bin[static_cast<std::size_t>(bin)]=hess.error(); break; }
                const std::array<const M*,6> hm{&hess->h_xx,&hess->h_xy,&hess->h_xz,&hess->h_yy,&hess->h_yz,&hess->h_zz};

                for(int spin=0;spin<2;++spin)
                {
                    if(has_cols)
                    {
                        P_sub[spin]=(*pd[spin])(*blk.cols,*blk.cols);
                        D_sub[spin]=(*dd[spin])(*blk.cols,*blk.cols);
                    }
                    const M &Pmat=has_cols?P_sub[spin]:*pd[spin];
                    const M &Dmat=has_cols?D_sub[spin]:*dd[spin];
                    phiP[spin].noalias()=blk.phi*Pmat;
                    phiD[spin].noalias()=blk.phi*Dmat;
                    for(int g=0;g<3;++g)
                    {
                        gP[spin][g].noalias()=blk.grad[g]*Pmat;
                        gD[spin][g].noalias()=blk.grad[g]*Dmat;
                    }
                }

                for(int k=0;k<3;++k)
                {
                    Eigen::RowVectorXd p_col=Eigen::RowVectorXd::Zero(nc);
                    Eigen::RowVectorXd d_col=Eigen::RowVectorXd::Zero(nc);
                    Eigen::VectorXd trans_pt=Eigen::VectorXd::Zero(n);
                    for(int spin=0;spin<2;++spin)
                    {
                        // Rho part: -2 * wp_rho * grad[k] * phiP
                        p_col.noalias()-=2.0*(wp_rho[spin].transpose()*blk.grad[k].cwiseProduct(phiP[spin]));
                        d_col.noalias()-=2.0*(wd_rho[spin].transpose()*blk.grad[k].cwiseProduct(phiD[spin]));
                        // Grad part: -2 * sum_g wp_grad[g] * (h[g][k] * phiP + grad[k] * gP[g])
                        // Point-translation grad part is the negative row-sum over all AOs.
                        Ap=M::Zero(n,nc);
                        Ad=M::Zero(n,nc);
                        for(int g=0;g<3;++g)
                        {
                            const M &hgk=*hm[hidx[g][k]];
                            Ep=hgk.cwiseProduct(phiP[spin])+blk.grad[k].cwiseProduct(gP[spin][g]);
                            Ed=hgk.cwiseProduct(phiD[spin])+blk.grad[k].cwiseProduct(gD[spin][g]);
                            Ap.noalias()+=wp_grad[spin][g].asDiagonal()*Ep;
                            Ad.noalias()+=wd_grad[spin][g].asDiagonal()*Ed;
                        }
                        p_col.noalias()-=2.0*Ap.colwise().sum();
                        d_col.noalias()-=2.0*Ad.colwise().sum();
                        trans_pt.noalias()+=2.0*(Ap.rowwise().sum()+Ad.rowwise().sum());
                    }
                    for(Eigen::Index j=0;j<nc;++j)
                    {
                        const int mu=has_cols?(*blk.cols)[static_cast<std::size_t>(j)]:static_cast<int>(j);
                        const int a=ao_atom[static_cast<std::size_t>(mu)];
                        lg(a,k)+=p_col(j);
                        lg(a,3+k)+=d_col(j);
                    }
                    for(Eigen::Index l=0;l<n;++l)
                        lg(grid.owner(p0+l),9+k)+=trans_pt(l);
                }
            }
        }
        M summed=M::Zero(static_cast<Eigen::Index>(mol.natoms),12);
        for(Eigen::Index bin=0;bin<nbins;++bin)
        {
            if(!err_bin[static_cast<std::size_t>(bin)].empty())
                return std::unexpected("UDH U8b XC-II: "+err_bin[static_cast<std::size_t>(bin)]);
            summed+=bins[static_cast<std::size_t>(bin)];
        }
        UDHCompleteXCIIGradient out;
        out.p_side_fixed=summed.middleCols(0,3); out.d_side_ao=summed.middleCols(3,3);
        out.becke_partition=summed.middleCols(6,3); out.point_translation=summed.middleCols(9,3);
        out.total=out.p_side_fixed+out.d_side_ao+out.becke_partition+out.point_translation;
        for(const auto *m:{&out.p_side_fixed,&out.d_side_ao,&out.becke_partition,&out.point_translation,&out.total})
            if(!m->allFinite()) return std::unexpected("UDH U8b XC-II: nonfinite geometry channel.");
        return out;
    }
}
