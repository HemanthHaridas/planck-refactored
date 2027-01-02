#include "udh_xc_ii.h"
#include "dft_gradient.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace DFT::Gradient
{
    namespace
    {
        using M=Eigen::MatrixXd;
        bool symmetric(const M &m,Eigen::Index n)
        { return m.rows()==n && m.cols()==n && m.allFinite() &&
            (m-m.transpose()).cwiseAbs().maxCoeff()<=1e-12*(1+m.cwiseAbs().maxCoeff()); }
        bool lda(const XC::Functional &f)
        { return f.is_lda_like() && f.spin()==XC::Spin::Polarized && (f.flags() & XC_FLAGS_HAVE_VXC) && (f.flags() & XC_FLAGS_HAVE_FXC); }
        bool finite(const DensityChannelOnGrid &d)
        { return d.rho.allFinite() && d.grad_x.allFinite() && d.grad_y.allFinite() && d.grad_z.allFinite(); }
        double gradient(const DensityChannelOnGrid &d,Eigen::Index p,int k)
        { return k==0?d.grad_x(p):k==1?d.grad_y(p):d.grad_z(p); }
    }

    std::expected<UDHCompleteXCIIGradient,std::string>
    build_udh_lda_complete_xc_ii_gradient(const UDHXCIIInputs &in)
    {
        if(!in.molecule || !in.basis || !in.molecular_grid || !in.ao_grid ||
            !in.exchange_functional || !in.correlation_functional)
            return std::unexpected("UDH U8a XC-II: missing input snapshot.");
        const auto &x=*in.exchange_functional,&c=*in.correlation_functional;
        const bool combined=x.is_combined_exchange_correlation();
        if(!lda(x) || (!combined && !lda(c)))
            return std::unexpected("UDH U8a XC-II: requires polarized LDA vxc/fxc functionals.");
        const auto &mol=*in.molecule; const auto &grid=*in.molecular_grid; const auto &ao=*in.ao_grid;
        const auto np=ao.npoints(),nb=ao.nbasis();
        if(mol.natoms==0 || mol.natoms>static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            mol._standard.rows()!=static_cast<Eigen::Index>(mol.natoms) || mol._standard.cols()!=3 ||
            !mol._standard.allFinite() || mol.atomic_numbers.size()!=static_cast<Eigen::Index>(mol.natoms) ||
            (mol.atomic_numbers.array()<=0).any() || nb<=0 || in.basis->nbasis()!=static_cast<std::size_t>(nb) ||
            np<=0 || np>std::numeric_limits<int>::max()/3 || grid.points.rows()!=np || grid.points.cols()!=4 ||
            grid.owner.size()!=np || grid.atomic_weights.size()!=np || grid.partition_weights.size()!=np ||
            !grid.points.allFinite() || !grid.atomic_weights.allFinite() || !grid.partition_weights.allFinite())
            return std::unexpected("UDH U8a XC-II: invalid molecule, AO or grid dimensions/values.");
        if(!std::all_of(ao.buffer.begin(),ao.buffer.end(),[](double v){ return std::isfinite(v); }))
            return std::unexpected("UDH U8a XC-II: invalid AO values/first derivatives.");
        for(const auto *d:{&in.ground_density.alpha,&in.ground_density.beta,&in.relaxed_density.alpha,&in.relaxed_density.beta})
            if(!symmetric(*d,nb)) return std::unexpected("UDH U8a XC-II: densities must be finite symmetric spin AO matrices.");
        for(Eigen::Index p=0;p<np;++p)
        {
            const double expected=grid.atomic_weights(p)*grid.partition_weights(p);
            if(grid.owner(p)<0 || grid.owner(p)>=static_cast<int>(mol.natoms) ||
                grid.partition_weights(p)<0 || grid.partition_weights(p)>1 || !std::isfinite(expected) ||
                std::abs(grid.points(p,3)-expected)>1e-12*(1+std::abs(expected)))
                return std::unexpected("UDH U8a XC-II: inconsistent owner/partition/atomic weight metadata.");
        }
        const auto atoms=atom_bf_lists(mol,*in.basis);
        if(!atoms) return std::unexpected("UDH U8a XC-II: "+atoms.error());
        auto ground=evaluate_density_on_grid(ao,in.ground_density.alpha,in.ground_density.beta);
        auto difference=evaluate_density_on_grid(ao,in.relaxed_density.alpha,in.relaxed_density.beta);
        if(!ground || !difference) return std::unexpected("UDH U8a XC-II: density evaluation failed.");
        if(!finite(ground->alpha) || !finite(ground->beta) || !finite(difference->alpha) || !finite(difference->beta) ||
            ground->alpha.rho.minCoeff()<0 || ground->beta.rho.minCoeff()<0)
            return std::unexpected("UDH U8a XC-II: nonfinite fields or negative reference spin density.");
        // D is signed: it is never packed as a ground density for libxc.
        std::vector<double> rho(static_cast<std::size_t>(2*np));
        for(Eigen::Index p=0;p<np;++p) { rho[2*p]=ground->alpha.rho(p); rho[2*p+1]=ground->beta.rho(p); }
        std::vector<double> exc,v,rr;
        const auto vx=x.evaluate_lda_exc_vxc(rho,static_cast<int>(np),exc,v);
        const auto fx=x.evaluate_lda_fxc(rho,static_cast<int>(np),rr);
        if(!vx) return std::unexpected("UDH U8a XC-II: "+vx.error());
        if(!fx) return std::unexpected("UDH U8a XC-II: "+fx.error());
        if(!combined)
        {
            std::vector<double> vc,rc;
            const auto cv=c.evaluate_lda_exc_vxc(rho,static_cast<int>(np),exc,vc);
            const auto cf=c.evaluate_lda_fxc(rho,static_cast<int>(np),rc);
            if(!cv) return std::unexpected("UDH U8a XC-II: "+cv.error());
            if(!cf) return std::unexpected("UDH U8a XC-II: "+cf.error());
            for(std::size_t k=0;k<v.size();++k) v[k]+=vc[k];
            for(std::size_t k=0;k<rr.size();++k) rr[k]+=rc[k];
        }
        for(const auto *a:{&v,&rr}) for(double value:*a)
            if(!std::isfinite(value)) return std::unexpected("UDH U8a XC-II: nonfinite XC potential/kernel.");
        // Build AO -> atom map for screened block BLAS-3 contraction.
        std::vector<int> ao_atom(static_cast<std::size_t>(nb), -1);
        for(std::size_t a=0;a<atoms->size();++a)
            for(int mu:(*atoms)[a]) ao_atom[static_cast<std::size_t>(mu)]=static_cast<int>(a);

        // Columns 3c..3c+2 of the block sum: c = 0 P side, 1 D side, 2 Becke
        // partition, 3 point translation. Screened BLAS-3 per block, fixed-bin
        // OpenMP reduction for bitwise thread-count invariance.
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
            M Pa_sub,Pb_sub,Da_sub,Db_sub,phiPa,phiPb,phiDa,phiDb;
            const Eigen::Index b_end=std::min(nblocks,(bin+1)*blocks_per_bin);
            for(Eigen::Index b=bin*blocks_per_bin;b<b_end && err_bin[static_cast<std::size_t>(bin)].empty();++b)
            {
                const AOBlockView blk=ao.block(b);
                const Eigen::Index p0=blk.p0, n=blk.n;
                if(n==0) continue;
                const bool has_cols=(blk.cols && !blk.cols->empty());
                const Eigen::Index nc=blk.cols?static_cast<Eigen::Index>(blk.cols->size()):nb;

                Eigen::VectorXd wqa(n),wqb(n),wva(n),wvb(n);
                for(Eigen::Index l=0;l<n;++l)
                {
                    const Eigen::Index p=p0+l;
                    if(grid.atomic_weights(p)==0.0)
                    {
                        wqa(l)=wqb(l)=wva(l)=wvb(l)=0.0;
                        continue;
                    }
                    const double weight=grid.points(p,3);
                    const double da=difference->alpha.rho(p),db=difference->beta.rho(p);
                    const double va=v[static_cast<std::size_t>(2*p)],vb=v[static_cast<std::size_t>(2*p+1)];
                    const double qa=da*rr[static_cast<std::size_t>(3*p)]+db*rr[static_cast<std::size_t>(3*p+1)];
                    const double qb=da*rr[static_cast<std::size_t>(3*p+1)]+db*rr[static_cast<std::size_t>(3*p+2)];
                    wqa(l)=weight*qa; wqb(l)=weight*qb;
                    wva(l)=weight*va; wvb(l)=weight*vb;
                    const double integrand=va*da+vb*db;
                    if(integrand!=0.0)
                    {
                        const auto partition=becke_partition_owner_derivatives(grid,mol,p);
                        if(!partition) { err_bin[static_cast<std::size_t>(bin)]=partition.error(); break; }
                        lg.middleCols(6,3)+=(grid.atomic_weights(p)*integrand)*(*partition);
                    }
                    const int own=grid.owner(p);
                    for(int k=0;k<3;++k)
                        lg(own,9+k)+=weight*(qa*gradient(ground->alpha,p,k)+qb*gradient(ground->beta,p,k)+
                            va*gradient(difference->alpha,p,k)+vb*gradient(difference->beta,p,k));
                }
                if(!err_bin[static_cast<std::size_t>(bin)].empty()) break;
                if(nc==0) continue;

                if(has_cols)
                {
                    Pa_sub=in.ground_density.alpha(*blk.cols,*blk.cols);
                    Pb_sub=in.ground_density.beta(*blk.cols,*blk.cols);
                    Da_sub=in.relaxed_density.alpha(*blk.cols,*blk.cols);
                    Db_sub=in.relaxed_density.beta(*blk.cols,*blk.cols);
                }
                const M &Pa=has_cols?Pa_sub:in.ground_density.alpha;
                const M &Pb=has_cols?Pb_sub:in.ground_density.beta;
                const M &Da=has_cols?Da_sub:in.relaxed_density.alpha;
                const M &Db=has_cols?Db_sub:in.relaxed_density.beta;
                phiPa.noalias()=blk.phi*Pa;
                phiPb.noalias()=blk.phi*Pb;
                phiDa.noalias()=blk.phi*Da;
                phiDb.noalias()=blk.phi*Db;
                for(int k=0;k<3;++k)
                {
                    const Eigen::RowVectorXd p_col=-2.0*(wqa.transpose()*(blk.grad[k].cwiseProduct(phiPa))+
                        wqb.transpose()*(blk.grad[k].cwiseProduct(phiPb)));
                    const Eigen::RowVectorXd d_col=-2.0*(wva.transpose()*(blk.grad[k].cwiseProduct(phiDa))+
                        wvb.transpose()*(blk.grad[k].cwiseProduct(phiDb)));
                    for(Eigen::Index j=0;j<nc;++j)
                    {
                        const int mu=has_cols?(*blk.cols)[static_cast<std::size_t>(j)]:static_cast<int>(j);
                        const int a=ao_atom[static_cast<std::size_t>(mu)];
                        lg(a,k)+=p_col(j);
                        lg(a,3+k)+=d_col(j);
                    }
                }
            }
        }
        M summed=M::Zero(static_cast<Eigen::Index>(mol.natoms),12);
        for(Eigen::Index bin=0;bin<nbins;++bin)
        {
            if(!err_bin[static_cast<std::size_t>(bin)].empty())
                return std::unexpected("UDH U8a XC-II: "+err_bin[static_cast<std::size_t>(bin)]);
            summed+=bins[static_cast<std::size_t>(bin)];
        }
        UDHCompleteXCIIGradient out;
        out.p_side_fixed=summed.middleCols(0,3); out.d_side_ao=summed.middleCols(3,3);
        out.becke_partition=summed.middleCols(6,3); out.point_translation=summed.middleCols(9,3);
        out.total=out.p_side_fixed+out.d_side_ao+out.becke_partition+out.point_translation;
        for(const auto *m:{&out.p_side_fixed,&out.d_side_ao,&out.becke_partition,&out.point_translation,&out.total})
            if(!m->allFinite()) return std::unexpected("UDH U8a XC-II: nonfinite geometry channel.");
        return out;
    }
}
