#include "udh_driver.h"
#include "dh_integrals.h"
#include "ks_potential.h"
#include "io/logging.h"
#include "post_hf/integrals.h"
#include "basis/spherical.h"
#include "integrals/os.h"
#include <algorithm>
#include <cmath>
#include <format>
#include <optional>

namespace DFT
{
    namespace
    {
        // Frozen-core PT2 (mp2_frozen): the UMP2 result spans the active
        // orbitals. Embed it in the full KS frame, amplitudes zero on any
        // frozen index, every frame orbital marked active (the U0 contract is
        // an all-active check, and it holds in this frame), and the frozen
        // ones returned separately for the RHS's frozen-active blocks
        // (docs/DH_GRADIENT_EXTENSIONS_SCOPE.md step 2).
        struct UDHFullFrame
        {
            HartreeFock::Correlation::UMP2Result r;
            Gradient::UDHFrozenOrbitals frozen;
        };

        std::expected<UDHFullFrame,std::string> embed_udh_pt2_in_full_frame(
            const HartreeFock::Correlation::UMP2Result &a,const HartreeFock::Calculator &calc)
        {
            const auto &scf=calc._info._scf;
            const auto &mol=calc._molecule;
            const int nelec=mol.total_nuclear_charge()-mol.charge,mult=static_cast<int>(mol.multiplicity);
            const int nmo=static_cast<int>(scf.alpha.mo_coefficients.cols());
            const int no[2]={(nelec+mult-1)/2,(nelec-mult+1)/2};
            const std::vector<int> *act[2]={&a.active_mo_alpha,&a.active_mo_beta};
            const int ao_[2]={a.nocca,a.noccb},av_[2]={a.nvira,a.nvirb};
            // Per spin: frame index of each active occupied / virtual orbital
            // (within the frame's occupied / virtual range), and the frozen ones.
            std::vector<int> occ[2],vir[2];
            UDHFullFrame out;
            for(int s=0;s<2;++s)
            {
                if(static_cast<int>(act[s]->size())!=ao_[s]+av_[s])
                    return std::unexpected("frozen-core frame: active orbital list does not match the UMP2 result");
                std::vector<bool> active(static_cast<std::size_t>(nmo),false);
                for(const int p:*act[s])
                {
                    if(p<0 || p>=nmo) return std::unexpected("frozen-core frame: active orbital outside the KS frame");
                    active[static_cast<std::size_t>(p)]=true;
                    (p<no[s]?occ[s]:vir[s]).push_back(p<no[s]?p:p-no[s]);
                }
                if(static_cast<int>(occ[s].size())!=ao_[s] || static_cast<int>(vir[s].size())!=av_[s])
                    return std::unexpected("frozen-core frame: active occupied/virtual counts do not match");
                auto &fz=s?out.frozen.beta:out.frozen.alpha;
                for(int p=0;p<nmo;++p) if(!active[static_cast<std::size_t>(p)]) fz.push_back(p);
            }
            const int nv[2]={nmo-no[0],nmo-no[1]};
            // t2_st[i][j][a][b]: i, a spin s; j, b spin t (aa, ab, bb).
            const auto pad=[&](const std::vector<double> &t2,int s,int t)
            {
                std::vector<double> full(static_cast<std::size_t>(no[s])*no[t]*nv[s]*nv[t],0.0);
                const int os=ao_[s],ot=ao_[t],vs=av_[s],vt=av_[t];
                for(int i=0;i<os;++i) for(int j=0;j<ot;++j) for(int x=0;x<vs;++x) for(int y=0;y<vt;++y)
                    full[((static_cast<std::size_t>(occ[s][i])*no[t]+occ[t][j])*nv[s]+vir[s][x])*nv[t]+vir[t][y]]=
                        t2[((static_cast<std::size_t>(i)*ot+j)*vs+x)*vt+y];
                return full;
            };
            const std::size_t want[3]={static_cast<std::size_t>(ao_[0])*ao_[0]*av_[0]*av_[0],
                static_cast<std::size_t>(ao_[0])*ao_[1]*av_[0]*av_[1],static_cast<std::size_t>(ao_[1])*ao_[1]*av_[1]*av_[1]};
            if(a.t2_aa.size()!=want[0] || a.t2_ab.size()!=want[1] || a.t2_bb.size()!=want[2])
                return std::unexpected("frozen-core frame: UMP2 amplitude extents do not match the active space");
            out.r=a;
            out.r.nocca=no[0]; out.r.noccb=no[1]; out.r.nvira=nv[0]; out.r.nvirb=nv[1];
            out.r.t2_aa=pad(a.t2_aa,0,0); out.r.t2_ab=pad(a.t2_ab,0,1); out.r.t2_bb=pad(a.t2_bb,1,1);
            out.r.mo_coeff_alpha=scf.alpha.mo_coefficients; out.r.mo_coeff_beta=scf.beta.mo_coefficients;
            out.r.mo_energy_alpha=scf.alpha.mo_energies; out.r.mo_energy_beta=scf.beta.mo_energies;
            for(int s=0;s<2;++s)
            {
                Eigen::VectorXd occv=Eigen::VectorXd::Zero(nmo); occv.head(no[s]).setOnes();
                std::vector<int> all(static_cast<std::size_t>(nmo));
                for(int p=0;p<nmo;++p) all[static_cast<std::size_t>(p)]=p;
                (s?out.r.mo_occ_beta:out.r.mo_occ_alpha)=occv;
                (s?out.r.active_mo_beta:out.r.active_mo_alpha)=std::move(all);
            }
            return out;
        }
    }

    std::expected<UDHGradientResult,std::string> build_udh_gradient_correction(
        HartreeFock::Calculator &calc,PreparedSystem &prepared,
        const XC::Functional &exchange,const XC::Functional &correlation,
        const HartreeFock::Correlation::UMP2Result &r_active,double c)
    {
        using namespace Gradient;
        using M=Eigen::MatrixXd;
        const auto error=[](const std::string &s)->std::expected<UDHGradientResult,std::string>
        { return std::unexpected("UDH driver: "+s); };
        const bool combined=exchange.is_combined_exchange_correlation();
        if(calc._scf._scf!=HartreeFock::SCFType::UHF || !calc._info._scf.is_uhf ||
            !calc._info._is_converged)
            return error("requires a converged UKS reference");
        UDHPT2Scope scope;
        scope.reference=calc._scf._scf; scope.basis=calc._basis._basis;
        scope.solvent=calc._solvation._model!=HartreeFock::SolvationModel::None;
        scope.range_separated=exchange.is_range_separated() || (!combined && correlation.is_range_separated());
        // Libxc 7 classifies hybrid meta-GGAs as MGGA too; hybrid metadata
        // is separate from the semilocal family. Use the shared wrapper.
        scope.meta_gga=exchange.is_meta_gga_like() || (!combined && correlation.is_meta_gga_like());
        if(scope.solvent || scope.range_separated || scope.meta_gga || !std::isfinite(c) ||
            calc._mp2.level_shift!=0 || !calc._mp2.with_t2)
            return error("requires global LDA/GGA, unshifted PT2 with T2, no solvent");
        std::optional<UDHFullFrame> frame;
        if(r_active.nocca+r_active.nvira<calc._info._scf.alpha.mo_coefficients.cols())
        {
            auto embedded=embed_udh_pt2_in_full_frame(r_active,calc);
            if(!embedded) return error(embedded.error());
            frame=std::move(*embedded);
        }
        const HartreeFock::Correlation::UMP2Result &r=frame?frame->r:r_active;
        // Checked in the working basis (n MOs = n working AOs); lifted to
        // Cartesian AOs below for the terms that run there.
        const auto n=static_cast<Eigen::Index>(calc.working_nbasis());
        const UDHOrbitalMatrices coeff{r.mo_coeff_alpha,r.mo_coeff_beta};
        const UDHSpinMatrices ground{calc._info._scf.alpha.density,calc._info._scf.beta.density};
        if(n==0 || r.nocca<0 || r.noccb<0 || r.nvira<=0 || r.nvirb<=0 ||
            r.nocca+r.nvira!=n || r.noccb+r.nvirb!=n ||
            coeff.alpha.rows()!=n || coeff.alpha.cols()!=n || coeff.beta.rows()!=n || coeff.beta.cols()!=n ||
            r.mo_energy_alpha.size()!=n || r.mo_energy_beta.size()!=n ||
            ground.alpha.rows()!=n || ground.alpha.cols()!=n || ground.beta.rows()!=n || ground.beta.cols()!=n ||
            !coeff.alpha.allFinite() || !coeff.beta.allFinite() || !ground.alpha.allFinite() || !ground.beta.allFinite())
            return error("inconsistent live UKS/PT2 dimensions or nonfinite data");
        if((ground.alpha-coeff.alpha.leftCols(r.nocca)*coeff.alpha.leftCols(r.nocca).transpose()).cwiseAbs().maxCoeff()>1e-9 ||
            (ground.beta-coeff.beta.leftCols(r.noccb)*coeff.beta.leftCols(r.noccb).transpose()).cwiseAbs().maxCoeff()>1e-9)
            return error("PT2 occupied spaces do not reproduce the live spin densities");
        // Do not trust a cached, possibly iteration-shifted Fock. Rebuild
        // from the same converged P/grid/functionals used by the response.
        // Split over MPI ranks as in the SCF; the potential comes back summed.
        const auto [xc_lo,xc_hi]=mpi_grid_slice(prepared.molecular_grid.points.rows());
        auto xc_grid=evaluate_current_density_and_xc(calc,prepared,exchange,correlation,xc_lo,xc_hi);
        if(!xc_grid) return error(xc_grid.error());
        auto potential=assemble_current_ks_potential(calc,prepared,*xc_grid,xc_lo,xc_hi);
        if(!potential) return error(potential.error());
        const UDHOrbitalMatrices f{r.mo_energy_alpha.asDiagonal(),r.mo_energy_beta.asDiagonal()};
        UDHGradientResult out;
        out.physical_fock_error=std::max(
            (coeff.alpha.transpose()*(calc._hcore+potential->alpha)*coeff.alpha-f.alpha).cwiseAbs().maxCoeff(),
            (coeff.beta.transpose()*(calc._hcore+potential->beta)*coeff.beta-f.beta).cwiseAbs().maxCoeff());
        if(!std::isfinite(out.physical_fock_error) || out.physical_fock_error>1e-8)
            return error(std::format("physical unshifted canonical Fock does not match PT2 snapshot (max error {:.6e}, limit 1e-8)",
                out.physical_fock_error));

        // Every term below except the MO ERI blocks and the energy contract runs
        // on Cartesian AOs: the grid, the direct J/K response and the derivative
        // integrals. In a spherical basis C and the ground densities are lifted
        // once (C_cart = Tᵀ C, P_cart = Tᵀ P T) and S is the Cartesian overlap,
        // so C_cartᵀ S_cart C_cart = Cᵀ S C = 1. MO-space quantities are
        // invariant and every AO quantity is a product of C columns, so the
        // lift is exact (docs/DH_GRADIENT_EXTENSIONS_SCOPE.md step 1). In a
        // Cartesian basis all three are the working ones.
        const bool spherical=calc._basis._basis==HartreeFock::BasisType::Spherical;
        const UDHOrbitalMatrices coeff_c{HartreeFock::BasisFunctions::mos_to_cartesian(calc._shells,coeff.alpha),
            HartreeFock::BasisFunctions::mos_to_cartesian(calc._shells,coeff.beta)};
        auto pa=HartreeFock::BasisFunctions::to_cartesian(calc._shells,ground.alpha);
        auto pb=HartreeFock::BasisFunctions::to_cartesian(calc._shells,ground.beta);
        if(!pa || !pb) return error(pa?pb.error():pa.error());
        const UDHSpinMatrices ground_c{std::move(*pa),std::move(*pb)};
        const M overlap_c=spherical?HartreeFock::ObaraSaika::_compute_1e(prepared.shell_pairs,calc._shells.nbasis()).first
                                   :M(calc._overlap);

        // The integrals the PT2 energy used: fitted under mp2_use_ri.
        std::vector<double> storage;
        auto eq40_source=dh_eq40_integral_source(calc,prepared.shell_pairs,storage);
        if(!eq40_source) return error(eq40_source.error());
        if(eq40_source->nao!=static_cast<std::size_t>(n)) return error("Eq. 40 integral source is not in the working basis");
        // The five Eq. 40 sectors per spin pair, from the RKS builder; no
        // complete MO tensor is formed. ab is electron 1 alpha, 2 beta.
        const auto occ=[&](int s)->M { return s?coeff.beta.leftCols(r.noccb):coeff.alpha.leftCols(r.nocca); };
        const auto vir=[&](int s)->M { return s?coeff.beta.rightCols(r.nvirb):coeff.alpha.rightCols(r.nvira); };
        UDHMOIntegrals blocks;
        for(int block=0;block<3;++block)
        {
            const int s=block==2,t=block!=0;
            auto built=build_dh_eq40_mo_eri_blocks(*eq40_source,occ(s),vir(s),occ(t),vir(t));
            if(!built) return error(built.error());
            (block==0?blocks.aa:block==1?blocks.ab:blocks.bb)=std::move(*built);
        }
        // U1 reads (i a|j b) in amplitude order [i][j][a][b].
        UDHPT2DirectIntegrals direct;
        for(int block=0;block<3;++block)
        {
            const int os=block==2?r.noccb:r.nocca,ot=block==0?r.nocca:r.noccb;
            const int vs=block==2?r.nvirb:r.nvira,vt=block==0?r.nvira:r.nvirb;
            const auto &g=(block==0?blocks.aa:block==1?blocks.ab:blocks.bb).ovov;
            auto &d=block==0?direct.aa:block==1?direct.ab:direct.bb;
            for(int i=0;i<os;++i) for(int j=0;j<ot;++j) for(int a=0;a<vs;++a) for(int b=0;b<vt;++b)
                d.push_back(g[((static_cast<std::size_t>(i)*vs+a)*ot+j)*vt+b]);
        }
        // In the full frame every orbital is active (frozen amplitudes are
        // zero), so U0 sees the all-active options it checks.
        HartreeFock::OptionsMP2 frame_mp2=calc._mp2;
        if(frame) { frame_mp2.frozen.clear(); scope.frozen=frame->frozen; }
        auto stationary=build_udh_pt2_stationary_contract(r,direct,calc._overlap,frame_mp2,c,scope);
        if(!stationary) return error(stationary.error());
        out.energy=stationary->energy;
        const UDHPT2Amplitudes t{r.nocca,r.noccb,r.nvira,r.nvirb,r.t2_aa,r.t2_ab,r.t2_bb};
        const double ax=exchange.fock_exchange_coefficient();
        // Under RI-JK the fitted operator the SCF used.
        auto fitted=make_dh_fitted_response(calc);
        if(!fitted) return error(fitted.error());
        const RankGrid rank_grid(prepared);
        auto response=make_udh_direct_ks_response_operator({&prepared.shell_pairs,rank_grid.grid.get(),
            rank_grid.ao,ground_c,&exchange,&correlation,ax,calc._integral._engine,calc._integral._tol_eri,
            fitted->coulomb,fitted->exchange});
        if(auto ready=rank_grid.reduce(response?"":response.error(),{});!ready) return error(ready.error());
        response->xc=[rank_grid,part=std::move(response->xc)](const UDHSpinMatrices &q)
            -> std::expected<UDHSpinMatrices,std::string>
        {
            auto v=part(q);
            auto summed=v?rank_grid.reduce("",{&v->alpha,&v->beta}):rank_grid.reduce(v.error(),{});
            if(!summed) return std::unexpected(summed.error());
            return v;
        };
        auto rhs=build_udh_orbital_rhs(t,blocks,c,coeff_c,overlap_c,f,*response,frame?&frame->frozen:nullptr);
        if(!rhs) return error(rhs.error());
        auto z=solve_udh_zvector({coeff_c,f,overlap_c,r.nocca,r.noccb,*response},rhs->total_ai);
        if(!z) return error(z.error());
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,"UDH Z-vector :",
            std::format("GMRES pairs={} iterations={} actions={} restarts={} residual={:.3e} seconds={:.6f}",
                rhs->total_ai.alpha.size()+rhs->total_ai.beta.size(),z->iterations,z->action_count,
                z->restarts,z->residual_max_abs,z->elapsed_seconds));
        out.rhs=rhs->total_ai; out.z=z->z_ai; out.z_residual=z->residual_max_abs;
        double rhs_max=0;
        for(const M *m:{&out.rhs.alpha,&out.rhs.beta}) if(m->size()) rhs_max=std::max(rhs_max,m->cwiseAbs().maxCoeff());
        out.scaled_z_residual=out.z_residual/(1+rhs_max);
        if(!std::isfinite(out.scaled_z_residual) || out.scaled_z_residual>1e-10)
            return error("scaled Z residual exceeds 1e-10");
        auto relaxed=build_udh_relaxed_difference_density(rhs->dprime,z->z_ai);
        if(!relaxed) return error(relaxed.error());
        auto w=build_udh_overlap_density(rhs->pair,*relaxed,coeff_c,f,overlap_c,*response);
        if(!w) return error(w.error());
        auto gamma=build_udh_two_particle_density(t,c,rhs->dprime,*relaxed,coeff_c,overlap_c,ax);
        if(!gamma) return error(gamma.error());
        auto dx=build_dh_eq33_derivative_integrals(calc);
        if(!dx) return error(dx.error());
        auto nonxc=build_dh_eq33_direct_non_xc_gradient(gamma->relaxed_ao.total,w->total_ao,
            make_udh_two_particle_source(*gamma,t,coeff_c,&coeff),*dx);
        if(!nonxc) return error(nonxc.error());
        out.non_xc=std::move(*nonxc);
        const UDHXCIIInputs xci{&calc._molecule,&calc._shells,rank_grid.grid.get(),rank_grid.ao.get(),
            ground_c,gamma->relaxed_ao.spin,&exchange,&correlation};
        // Per AO block; the GGA builder makes each block's AO Hessian.
        auto xc=exchange.is_lda_like() && (combined || correlation.is_lda_like())
            ? build_udh_lda_complete_xc_ii_gradient(xci)
            : build_udh_gga_complete_xc_ii_gradient({xci});
        auto summed=xc
            ? rank_grid.reduce("",{&xc->p_side_fixed,&xc->d_side_ao,&xc->becke_partition,&xc->point_translation,&xc->total})
            : rank_grid.reduce(xc.error(),{});
        if(!summed) return error(summed.error());
        out.xc=std::move(*xc);
        const auto atoms=static_cast<Eigen::Index>(calc._molecule.natoms);
        if(out.non_xc.total.size()!=3*atoms || out.xc.total.rows()!=atoms || out.xc.total.cols()!=3)
            return error("invalid correction coordinate layout");
        out.correction=out.xc.total;
        for(Eigen::Index a=0;a<atoms;++a) for(int q=0;q<3;++q) out.correction(a,q)+=out.non_xc.total(3*a+q);
        if(!out.correction.allFinite()) return error("nonfinite Eq. 33 correction");
        out.assembled=true;
        return out;
    }
}
