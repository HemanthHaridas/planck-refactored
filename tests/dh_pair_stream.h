#ifndef PLANCK_TESTS_DH_PAIR_STREAM_H
#define PLANCK_TESTS_DH_PAIR_STREAM_H

// The Eq. 47 pair density as literal AO tiles, one index transformed at a time
// from the pair channels. It was the production path until the contraction moved
// to the shared gradient loop (docs/DH_GRADIENT_PARALLEL_SCOPE.md step 4) and is
// kept as an independent reference for it, itself checked against the
// eight-index sum in dh_o5_backtransform.cpp.

#include "dft/dh_pt2_gradient.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <functional>
#include <string>
#include <vector>

namespace DFT::Gradient::TestOracle
{
    // O7.4.4: bounded four-index output tiles.  The producer streams
    // [local_mu, local_nu, local_kappa, local_tau] blocks and never creates
    // the former [i,nu,kappa,tau] penultimate tensor.
    using DHEq47RawAOBlockConsumer = std::function<std::expected<void, std::string>(
        int mu_begin, int mu_count, int nu_begin, int nu_count,
        int kappa_begin, int kappa_count, int tau_begin, int tau_count,
        const std::vector<double> &tile)>;

    // Optional conservative ledger for the O7.4.4 producer. It counts the
    // largest simultaneous vector payload, including a transform's input and
    // output while that replacement is in flight, plus an emitted mu tile.
    struct DHEq47BlockWorkspace
    {
        std::size_t peak_live_elements = 0;
        std::size_t peak_output_slab_elements = 0;
        std::size_t peak_emitted_tile_elements = 0;
    };

    // Streams bounded AO blocks of the summed channels, so one derivative
    // traversal serves every channel. A channel with an empty extent adds zero.
    [[nodiscard]] inline std::expected<void, std::string>
    for_each_dh_pair_ao_block(
        int n_ao, const std::vector<DHPairChannel> &channels,
        int occupied_tile, int mu_tile, int nu_tile, int kappa_tile, int tau_tile,
        const DHEq47RawAOBlockConsumer &consumer,
        DHEq47BlockWorkspace *workspace = nullptr);

    [[nodiscard]] inline std::expected<void, std::string>
    for_each_dh_eq47_nonseparable_raw_ao_block(
        const DHPT2AmplitudeDensity &amplitudes,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        int occupied_tile, int mu_tile, int nu_tile, int kappa_tile, int tau_tile,
        const DHEq47RawAOBlockConsumer &consumer,
        DHEq47BlockWorkspace *workspace = nullptr);

    // Preserve row-major tensor order while replacing one index. For each
    // prefix, map [old-index, suffix] and multiply C[new,old] into column
    // panels. Only the input and output tensors coexist; no permuted copy,
    // full AO-by-MO-quartet product, or repeated amplitude sum is formed.
    inline std::vector<double> transform_pair_axis(const std::vector<double> &input,
        std::array<std::size_t,4> &shape, int axis,
        const Eigen::Ref<const Eigen::MatrixXd> &coefficients, int column_tile)
    {
        std::size_t prefix=1, suffix=1;
        for(int k=0;k<axis;++k) prefix*=shape[k];
        for(int k=axis+1;k<4;++k) suffix*=shape[k];
        const std::size_t old=shape[axis], nao=coefficients.rows();
        std::vector<double> output(prefix*nao*suffix);
        using RowMatrix=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
        if(suffix==1)
        {
            // The last-index transform is one batched matrix product, not
            // one matrix-vector call for every i,a,j prefix.
            const Eigen::Map<const RowMatrix> source(input.data(),prefix,old);
            Eigen::Map<RowMatrix> target(output.data(),prefix,nao);
            for(std::size_t begin=0;begin<prefix;begin+=column_tile)
            {
                const auto width=static_cast<Eigen::Index>(std::min<std::size_t>(column_tile,prefix-begin));
                target.middleRows(begin,width).noalias() = source.middleRows(begin,width) * coefficients.transpose();
            }
            shape[axis]=nao;
            return output;
        }
        for(std::size_t p=0;p<prefix;++p)
        {
            const Eigen::Map<const RowMatrix> source(input.data()+p*old*suffix,old,suffix);
            Eigen::Map<RowMatrix> target(output.data()+p*nao*suffix,nao,suffix);
            for(std::size_t begin=0;begin<suffix;begin+=column_tile)
            {
                const auto width=static_cast<Eigen::Index>(std::min<std::size_t>(column_tile,suffix-begin));
                target.middleCols(begin,width).noalias() = coefficients * source.middleCols(begin,width);
            }
        }
        shape[axis]=nao;
        return output;
    }

    inline std::expected<void, std::string>
    for_each_dh_eq47_nonseparable_raw_ao_block(
        const DHPT2AmplitudeDensity &amplitudes,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        int occupied_tile, int mu_tile, int nu_tile, int kappa_tile, int tau_tile,
        const DHEq47RawAOBlockConsumer &consumer,
        DHEq47BlockWorkspace *workspace)
    {
        const int no=amplitudes.n_occ, nv=amplitudes.n_virt;
        if (no<=0 || nv<=0 || mo_coeff.rows()<=0 || mo_coeff.cols()!=no+nv || !amplitudes.has_tilde_storage())
            return std::unexpected("DH Eq. 47 blocked backtransform: invalid dimensions, tiles, coefficients, or amplitudes.");
        const Eigen::MatrixXd coefficients=mo_coeff;
        return for_each_dh_pair_ao_block(static_cast<int>(coefficients.rows()),
            {make_dh_eq47_pair_channel(amplitudes,coefficients)},
            occupied_tile,mu_tile,nu_tile,kappa_tile,tau_tile,consumer,workspace);
    }

    inline std::expected<void, std::string>
    for_each_dh_pair_ao_block(
        int nao, const std::vector<DHPairChannel> &channels,
        int occupied_tile, int mu_tile, int nu_tile, int kappa_tile, int tau_tile,
        const DHEq47RawAOBlockConsumer &consumer,
        DHEq47BlockWorkspace *workspace)
    {
        if (nao<=0 || occupied_tile<=0 || mu_tile<=0 || nu_tile<=0 || kappa_tile<=0 || tau_tile<=0 || !consumer)
            return std::unexpected("DH pair AO backtransform: invalid AO extent, tiles, or consumer.");
        for (const auto &channel : channels)
        {
            if (channel.n_occ_s<0 || channel.n_virt_s<0 || channel.n_occ_t<0 || channel.n_virt_t<0)
                return std::unexpected("DH pair AO backtransform: negative channel extent.");
            if (channel.empty()) continue;
            if (!channel.c_s || !channel.c_t || !channel.fill_amplitudes ||
                channel.c_s->rows()!=nao || channel.c_s->cols()!=channel.n_occ_s+channel.n_virt_s ||
                channel.c_t->rows()!=nao || channel.c_t->cols()!=channel.n_occ_t+channel.n_virt_t ||
                !channel.c_s->allFinite() || !channel.c_t->allFinite())
                return std::unexpected("DH pair AO backtransform: invalid channel coefficients or amplitudes.");
        }
        if (workspace) *workspace = {};
        const auto record = [workspace](std::size_t live, std::size_t slab, std::size_t emitted)
        {
            if (!workspace) return;
            workspace->peak_live_elements=std::max(workspace->peak_live_elements,live);
            workspace->peak_output_slab_elements=std::max(workspace->peak_output_slab_elements,slab);
            workspace->peak_emitted_tile_elements=std::max(workspace->peak_emitted_tile_elements,emitted);
        };
        using RowMatrix=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
        for (int tau0=0; tau0<nao; tau0+=tau_tile)
        {
            const int ntile=std::min(tau_tile,nao-tau0);
            for (int kappa0=0; kappa0<nao; kappa0+=kappa_tile)
            {
                const int ktile=std::min(kappa_tile,nao-kappa0);
                for (int nu0=0; nu0<nao; nu0+=nu_tile)
                {
                    const int vtile=std::min(nu_tile,nao-nu0);
                    const std::size_t suffix=static_cast<std::size_t>(vtile)*ktile*ntile;
                    std::vector<double> output(static_cast<std::size_t>(nao)*suffix,0.0);
                    record(output.size(),output.size(),0);
                    Eigen::Map<RowMatrix> result(output.data(),nao,static_cast<Eigen::Index>(suffix));
                    for (const auto &channel : channels)
                    {
                        if (channel.empty()) continue;
                        const int os=channel.n_occ_s, vs=channel.n_virt_s, ot=channel.n_occ_t, vt=channel.n_virt_t;
                        const Eigen::MatrixXd &cs=*channel.c_s, &ct=*channel.c_t;
                        for (int i0=0; i0<os; i0+=occupied_tile)
                        {
                            const int itile=std::min(occupied_tile,os-i0);
                            std::vector<double> tensor(static_cast<std::size_t>(itile)*vs*ot*vt);
                            record(output.size()+tensor.size(),output.size(),0);
                            channel.fill_amplitudes(i0,itile,tensor.data());
                            std::array<std::size_t,4> shape{static_cast<std::size_t>(itile),static_cast<std::size_t>(vs),
                                static_cast<std::size_t>(ot),static_cast<std::size_t>(vt)};
                            record(output.size()+tensor.size()+static_cast<std::size_t>(itile)*vs*ot*ntile,output.size(),0);
                            tensor=transform_pair_axis(tensor,shape,3,
                                ct.middleRows(tau0,ntile).rightCols(vt),tau_tile);
                            record(output.size()+tensor.size()+static_cast<std::size_t>(itile)*vs*ktile*ntile,output.size(),0);
                            tensor=transform_pair_axis(tensor,shape,2,
                                ct.middleRows(kappa0,ktile).leftCols(ot),kappa_tile);
                            record(output.size()+tensor.size()+static_cast<std::size_t>(itile)*vtile*ktile*ntile,output.size(),0);
                            tensor=transform_pair_axis(tensor,shape,1,
                                cs.middleRows(nu0,vtile).rightCols(vs),nu_tile);
                            if (tensor.size()!=static_cast<std::size_t>(itile)*suffix)
                                return std::unexpected("DH pair AO backtransform: invalid intermediate extent.");
                            const Eigen::Map<const RowMatrix> source(tensor.data(),itile,static_cast<Eigen::Index>(suffix));
                            result.noalias() += cs.leftCols(os).middleCols(i0,itile)*source;
                        }
                    }
                    if (!std::all_of(output.begin(),output.end(),[](double x){ return std::isfinite(x); }))
                        return std::unexpected("DH pair AO backtransform: nonfinite output tile.");
                    for (int mu0=0; mu0<nao; mu0+=mu_tile)
                    {
                        const int mtile=std::min(mu_tile,nao-mu0);
                        std::vector<double> tile(static_cast<std::size_t>(mtile)*suffix);
                        record(output.size()+tile.size(),output.size(),tile.size());
                        std::copy(output.begin()+static_cast<std::size_t>(mu0)*suffix,
                            output.begin()+static_cast<std::size_t>(mu0+mtile)*suffix,tile.begin());
                        auto consumed=consumer(mu0,mtile,nu0,vtile,kappa0,ktile,tau0,ntile,tile);
                        if (!consumed) return std::unexpected(consumed.error());
                    }
                }
            }
        }
        return {};
    }
}
#endif
