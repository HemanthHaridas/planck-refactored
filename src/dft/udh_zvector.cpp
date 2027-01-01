#include "udh_zvector.h"

#include "base/rotation_block.h"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>

namespace DFT::Gradient
{
    namespace
    {
        using M=Eigen::MatrixXd;
        using V=Eigen::VectorXd;
        using Orb=UDHOrbitalMatrices;
        double maxabs(const M &m) { return m.size()?m.cwiseAbs().maxCoeff():0; }
        struct Layout
        {
            Eigen::Index oa,ob,va,vb,na,nb,n;
            HartreeFock::RotationBlock alpha() const { return {oa,va}; }
            HartreeFock::RotationBlock beta() const { return {ob,vb,na}; }
        };
        std::expected<Layout,std::string> layout(const UDHZVectorInputs &in)
        {
            const auto nao=in.overlap_ao.rows();
            if (nao<=0 || in.overlap_ao.cols()!=nao || !in.overlap_ao.allFinite() ||
                maxabs(in.overlap_ao-in.overlap_ao.transpose())>1e-12*(1+maxabs(in.overlap_ao)) ||
                Eigen::LLT<M>(in.overlap_ao).info()!=Eigen::Success)
                return std::unexpected("UDH U4: invalid positive-definite AO metric.");
            const auto valid=[nao,&in](const M &c,const M &f,int occupied)
            {
                if (c.rows()!=nao || c.cols()>nao || occupied<0 || occupied>c.cols() ||
                    f.rows()!=c.cols() || f.cols()!=c.cols() || !c.allFinite() || !f.allFinite()) return false;
                const M diagonal=f.diagonal().asDiagonal();
                return maxabs(c.transpose()*in.overlap_ao*c-M::Identity(c.cols(),c.cols()))<=1e-10 &&
                    maxabs(f-diagonal)<=1e-10*(1+maxabs(f));
            };
            const auto &op=in.response;
            if (!valid(in.mo_coeff.alpha,in.fock_mo.alpha,in.nocc_alpha) ||
                !valid(in.mo_coeff.beta,in.fock_mo.beta,in.nocc_beta) ||
                op.nbasis!=nao || !std::isfinite(op.exact_exchange) || op.exact_exchange<0 ||
                !op.coulomb || !op.xc || (op.exact_exchange!=0 && !op.exchange))
                return std::unexpected("UDH U4: invalid canonical orbitals, occupations or physical response.");
            Layout l{in.nocc_alpha,in.nocc_beta,in.mo_coeff.alpha.cols()-in.nocc_alpha,
                in.mo_coeff.beta.cols()-in.nocc_beta,0,0,0};
            const auto limit=std::numeric_limits<int>::max()/2;
            if ((l.va && l.oa>limit/l.va) || (l.vb && l.ob>limit/l.vb))
                return std::unexpected("UDH U4: orbital pair count overflow.");
            l.na=l.oa*l.va; l.nb=l.ob*l.vb; l.n=l.na+l.nb;
            return l;
        }
        bool valid_trial(const Orb &x,const Layout &l)
        { return x.alpha.rows()==l.va && x.alpha.cols()==l.oa && x.beta.rows()==l.vb &&
            x.beta.cols()==l.ob && x.alpha.allFinite() && x.beta.allFinite(); }
        V pack(const Orb &x,const Layout &l)
        {
            V v(l.n);
            v<<l.alpha().pack(x.alpha),l.beta().pack(x.beta);
            return v;
        }
        Orb unpack(const V &v,const Layout &l)
        {
            return {l.alpha().unpack(v),l.beta().unpack(v)};
        }
        // The three pieces of Eq. 27: the AO density of a trial, the vo block of an
        // AO response, and the orbital-energy term.
        UDHSpinMatrices trial_density(const UDHZVectorInputs &in,const Orb &x,const Layout &l)
        {
            const auto one=[](const M &c,const M &u,Eigen::Index o)->M
            { const M raw=c.rightCols(u.rows())*u*c.leftCols(o).transpose(); return raw+raw.transpose(); };
            return {one(in.mo_coeff.alpha,x.alpha,l.oa),one(in.mo_coeff.beta,x.beta,l.ob)};
        }
        Orb project(const UDHZVectorInputs &in,const UDHSpinMatrices &ao,const Layout &l)
        {
            return {in.mo_coeff.alpha.rightCols(l.va).transpose()*ao.alpha*in.mo_coeff.alpha.leftCols(l.oa),
                in.mo_coeff.beta.rightCols(l.vb).transpose()*ao.beta*in.mo_coeff.beta.leftCols(l.ob)};
        }
        Orb orbital_term(const UDHZVectorInputs &in,const Orb &x,const Layout &l)
        {
            Orb out{M::Zero(l.va,l.oa),M::Zero(l.vb,l.ob)};
            for (Eigen::Index a=0;a<l.va;++a) for(Eigen::Index i=0;i<l.oa;++i)
                out.alpha(a,i)=(in.fock_mo.alpha(l.oa+a,l.oa+a)-in.fock_mo.alpha(i,i))*x.alpha(a,i);
            for (Eigen::Index a=0;a<l.vb;++a) for(Eigen::Index i=0;i<l.ob;++i)
                out.beta(a,i)=(in.fock_mo.beta(l.ob+a,l.ob+a)-in.fock_mo.beta(i,i))*x.beta(a,i);
            return out;
        }
    }

    std::expected<UDHEq27Action,std::string> apply_udh_eq27_hessian(
        const UDHZVectorInputs &in,const UDHOrbitalMatrices &trial_ai)
    {
        auto l=layout(in); if (!l) return std::unexpected(l.error());
        if (!valid_trial(trial_ai,*l)) return std::unexpected("UDH U4: invalid finite vo trial/RHS shapes.");
        UDHEq27Action out;
        out.delta_density=trial_density(in,trial_ai,*l);
        auto response=in.response.apply_channels(out.delta_density);
        if (!response) return std::unexpected(response.error());
        out.coulomb=project(in,{response->coulomb,response->coulomb},*l);
        out.exchange=project(in,response->exchange,*l);
        out.xc_from_alpha=project(in,response->xc_from_alpha,*l);
        out.xc_from_beta=project(in,response->xc_from_beta,*l);
        out.orbital=orbital_term(in,trial_ai,*l);
        out.total={out.orbital.alpha+out.coulomb.alpha+out.exchange.alpha+out.xc_from_alpha.alpha+out.xc_from_beta.alpha,
            out.orbital.beta+out.coulomb.beta+out.exchange.beta+out.xc_from_alpha.beta+out.xc_from_beta.beta};
        if (!valid_trial(out.total,*l)) return std::unexpected("UDH U4: nonfinite orbital action.");
        return out;
    }

    std::expected<UDHZVectorProducts,std::string> solve_udh_zvector(
        const UDHZVectorInputs &in,const UDHOrbitalMatrices &rhs,const DHZVectorOptions &options)
    {
        auto dimensions=layout(in); if (!dimensions) return std::unexpected(dimensions.error());
        const auto l=*dimensions;
        if (!valid_trial(rhs,l)) return std::unexpected("UDH U4: invalid RHS shapes or values.");
        UDHZVectorProducts out; out.snapshot=in; out.rhs_ai=rhs;
        const DFT::Response::Action apply=[&](const V &v)->std::expected<V,std::string>
        {
            // Only the total: one XC pass, where the channels above need two.
            const Orb x=unpack(v,l);
            if (!valid_trial(x,l)) return std::unexpected("UDH U4: invalid finite vo trial/RHS shapes.");
            auto response=in.response.apply(trial_density(in,x,l));
            if (!response) return std::unexpected(response.error());
            const Orb orbital=orbital_term(in,x,l), coupled=project(in,*response,l);
            const Orb total{orbital.alpha+coupled.alpha,orbital.beta+coupled.beta};
            if (!valid_trial(total,l)) return std::unexpected("UDH U4: nonfinite orbital action.");
            return pack(total,l);
        };
        V diagonal(l.n);
        diagonal<<l.alpha().gaps(in.fock_mo.alpha.diagonal()),l.beta().gaps(in.fock_mo.beta.diagonal());
        auto z=solve_packed_zvector(apply,-pack(rhs,l),diagonal,options,out,"UDH U4 Z-vector");
        if (!z) return std::unexpected(z.error());
        out.z_ai=unpack(*z,l);
        return out;
    }
}
