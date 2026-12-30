#include "dh_pt2_gradient.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#ifdef USE_OPENMP
#include <omp.h>
#endif

#include "analytic_hessian.h"
#include "dft_gradient.h"
#include "integrals/base.h"

namespace
{
    std::size_t idx(int i, int j, int a, int b, int no, int nv)
    {
        return ((static_cast<std::size_t>(i) * no + j) * nv + a) * nv + b;
    }

    std::size_t eri_idx(int p, int q, int r, int s, int nmo)
    {
        return ((static_cast<std::size_t>(p) * nmo + q) * nmo + r) * nmo + s;
    }

    // Pack only a bounded slice of the reduction dimension. Both operands
    // are owned before GEMM; no tensor-layout or permutation symmetry is
    // delegated to Eigen. Output and packing require quadratic and linear
    // (at fixed tile width) storage, respectively.
    template<class Left, class Right>
    Eigen::MatrixXd tiled_product(int rows, int cols, std::size_t reduction,
        int tile, Left left, Right right)
    {
        Eigen::MatrixXd out = Eigen::MatrixXd::Zero(rows, cols);
        const int capacity=static_cast<int>(std::min<std::size_t>(tile,reduction));
        Eigen::MatrixXd a(rows,capacity), b(capacity,cols);
        for (std::size_t begin = 0; begin < reduction; begin += tile)
        {
            const int width = static_cast<int>(std::min<std::size_t>(tile, reduction-begin));
            for (int k = 0; k < width; ++k)
            {
                for (int p = 0; p < rows; ++p) a(p,k) = left(p,begin+k);
                for (int q = 0; q < cols; ++q) b(k,q) = right(begin+k,q);
            }
            out.noalias() += a.leftCols(width) * b.topRows(width);
        }
        return out;
    }

    // Preserve row-major tensor order while replacing one index. For each
    // prefix, map [old-index, suffix] and multiply C[new,old] into column
    // panels. Only the input and output tensors coexist; no permuted copy,
    // full AO-by-MO-quartet product, or repeated amplitude sum is formed.
    std::vector<double> transform_pair_axis(const std::vector<double> &input,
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
}

namespace DFT::Gradient
{
    namespace
    {
        // The (a, b) spatial component of an AO Hessian, symmetric in a and b.
        const Eigen::MatrixXd &hessian_component(const AOGridHessian &h, int a, int b)
        {
            const Eigen::MatrixXd *m[3][3] = {
                {&h.h_xx, &h.h_xy, &h.h_xz}, {&h.h_xy, &h.h_yy, &h.h_yz}, {&h.h_xz, &h.h_yz, &h.h_zz}};
            return *m[a][b];
        }
    }

    double DHTildeAmplitudePairTile::at(int i, int j, int a, int b) const
    {
        if (n_virt<=0 || i<0 || j<0 || a<0 || b<0)
            return std::numeric_limits<double>::quiet_NaN();
        const int p=i*n_virt+a, q=j*n_virt+b;
        if (p<p0 || p>=p0+rows || q<q0 || q>=q0+cols ||
            values.size()!=static_cast<std::size_t>(rows)*cols)
            return std::numeric_limits<double>::quiet_NaN();
        return values[static_cast<std::size_t>(p-p0)*cols+(q-q0)];
    }

    double DHPT2AmplitudeDensity::tilde(int i, int j, int a, int b) const
    {
        const std::size_t need=static_cast<std::size_t>(n_occ)*n_occ*n_virt*n_virt;
        const auto at=[this](int ii,int jj,int aa,int bb)
        { return ((static_cast<std::size_t>(ii)*n_occ+jj)*n_virt+aa)*n_virt+bb; };
        if (i<0 || j<0 || a<0 || b<0 || i>=n_occ || j>=n_occ || a>=n_virt || b>=n_virt)
            return std::numeric_limits<double>::quiet_NaN();
        // Do not infer the representation from vector emptiness: a corrupted
        // one-amplitude Materialized object is empty after truncation.
        if (storage==DHTildeAmplitudeStorage::Materialized)
            return t_tilde.size()==need ? t_tilde[at(i,j,a,b)]
                                        : std::numeric_limits<double>::quiet_NaN();
        if (!t_tilde.empty() || source_pt2==nullptr || !source_pt2->has_t2())
            return std::numeric_limits<double>::quiet_NaN();
        return c_pt2*2.0/static_cast<double>(1+(i==j))*
            (2.0*source_pt2->t2_at(i,j,a,b)-source_pt2->t2_at(i,j,b,a));
    }

    bool DHPT2AmplitudeDensity::has_tilde_storage() const
    {
        const std::size_t need=static_cast<std::size_t>(n_occ)*n_occ*n_virt*n_virt;
        return storage==DHTildeAmplitudeStorage::Materialized
            ? t_tilde.size()==need
            : (t_tilde.empty() && source_pt2!=nullptr && source_pt2->has_t2());
    }

    DHAmplitudeOwnershipAudit audit_dh_amplitude_ownership(
        const HartreeFock::Correlation::RMP2Result &result,
        const DHPT2AmplitudeDensity &amplitudes)
    {
        DHAmplitudeOwnershipAudit out;
        out.raw_t2_bytes=result.t2.size()*sizeof(double);
        out.packed_t2_bytes=result.t2_pair_packed.size()*sizeof(double);
        out.source_resident_bytes=result.t2_source ? result.t2_source->resident_bytes() : 0;
        out.tilde_bytes=amplitudes.t_tilde.size()*sizeof(double);
        out.source_valid=amplitudes.storage==DHTildeAmplitudeStorage::SourceView &&
            amplitudes.source_pt2==&result && result.t2_source &&
            result.t2_source->n_occ()==result.n_occ && result.t2_source->n_virt()==result.n_virt;
        return out;
    }

    std::expected<void, std::string>
    DHPT2AmplitudeDensity::for_each_pair_tile(
        int pair_tile_width, const DHTildeAmplitudePairTileConsumer &consumer) const
    {
        if (!has_tilde_storage() || pair_tile_width<=0 || !consumer)
            return std::unexpected("DH PT2 tilde tile stream: invalid source, width, or consumer.");
        const int npair=n_occ*n_virt;
        for (int p0=0;p0<npair;p0+=pair_tile_width)
            for (int q0=0;q0<npair;q0+=pair_tile_width)
            {
                const int rows=std::min(pair_tile_width,npair-p0);
                const int cols=std::min(pair_tile_width,npair-q0);
                auto tile=read_pair_tile(p0,q0,rows,cols);
                if (!tile) return std::unexpected(tile.error());
                if (!consumer(*tile)) return {};
            }
        return {};
    }

    std::expected<DHTildeAmplitudePairTile, std::string>
    DHPT2AmplitudeDensity::read_pair_tile(int p0, int q0, int rows, int cols) const
    {
        const int npair=n_occ*n_virt;
        if (!has_tilde_storage() || p0<0 || q0<0 || rows<=0 || cols<=0 ||
            p0+rows>npair || q0+cols>npair)
            return std::unexpected("DH PT2 tilde tile read: invalid source or rectangle.");
        DHTildeAmplitudePairTile tile{n_virt,p0,q0,rows,cols,
            std::vector<double>(static_cast<std::size_t>(rows)*cols)};
        if (storage==DHTildeAmplitudeStorage::Materialized)
        {
            for (int ip=0;ip<rows;++ip)
                for (int iq=0;iq<cols;++iq)
                {
                    const int p=p0+ip, q=q0+iq;
                    tile.values[static_cast<std::size_t>(ip)*cols+iq]=
                        tilde(p/n_virt,q/n_virt,p%n_virt,q%n_virt);
                }
            return tile;
        }
        // Eq. (39) from bounded reads of the canonical T2, which may be a
        // scratch file: never one element at a time. The direct t_ij^ab are
        // this rectangle; within one occupied pair (i,j) their exchange
        // partners t_ij^ba, for a in [a0,a1) and b in [b0,b1), are the
        // rectangle (i b0..b1, j a0..a1).
        const auto direct=HartreeFock::Correlation::read_rmp2_t2_pair_tile(*source_pt2,p0,q0,rows,cols);
        if (!direct) return std::unexpected("DH PT2 tilde tile read: "+direct.error());
        for (int i=p0/n_virt;i*n_virt<p0+rows;++i)
            for (int j=q0/n_virt;j*n_virt<q0+cols;++j)
            {
                const int pi=i*n_virt, qj=j*n_virt;
                const int a0=std::max(p0-pi,0), a1=std::min(p0+rows-pi,n_virt);
                const int b0=std::max(q0-qj,0), b1=std::min(q0+cols-qj,n_virt);
                const auto exchange=HartreeFock::Correlation::read_rmp2_t2_pair_tile(
                    *source_pt2,pi+b0,qj+a0,b1-b0,a1-a0);
                if (!exchange) return std::unexpected("DH PT2 tilde tile read: "+exchange.error());
                const double scale=c_pt2*2.0/static_cast<double>(1+(i==j));
                for (int a=a0;a<a1;++a)
                    for (int b=b0;b<b1;++b)
                    {
                        const std::size_t at=static_cast<std::size_t>(pi+a-p0)*cols+(qj+b-q0);
                        tile.values[at]=scale*(2.0*direct->values[at]-
                            exchange->values[static_cast<std::size_t>(b-b0)*(a1-a0)+(a-a0)]);
                    }
            }
        return tile;
    }

    std::expected<DHEq41ResponseOperator, std::string>
    make_dh_eq41_response_operator(
        double exact_exchange,
        DHResponseFn coulomb,
        DHResponseFn exchange,
        DHResponseFn xc)
    {
        if (!std::isfinite(exact_exchange) || exact_exchange < 0.0 ||
            !coulomb || !xc || (exact_exchange != 0.0 && !exchange))
            return std::unexpected("DH Eq. 41 response: invalid channel configuration.");
        return DHEq41ResponseOperator{exact_exchange, std::move(coulomb),
                                    std::move(exchange), std::move(xc)};
    }

    std::expected<DHEq41ResponseOperator, std::string>
    make_dh_eq41_direct_eri_response_operator(const DHEq41DirectERIInputs &inputs)
    {
        if (inputs.shell_pairs == nullptr || inputs.nbasis == 0 ||
            !std::isfinite(inputs.tol_eri) || inputs.tol_eri < 0.0 ||
            static_cast<bool>(inputs.fitted_coulomb) != static_cast<bool>(inputs.fitted_exchange))
            return std::unexpected("DH Eq. 41 response: invalid direct-ERI inputs.");
        if (inputs.fitted_coulomb)
        {
            // RI-JK: the fitted operator the SCF used; paired J/K is two builds.
            auto response = make_dh_eq41_response_operator(inputs.exact_exchange,
                inputs.fitted_coulomb, inputs.fitted_exchange, inputs.xc);
            if (!response) return std::unexpected(response.error());
            response->paired_coulomb_exchange = [j = inputs.fitted_coulomb, k = inputs.fitted_exchange](
                const Eigen::Ref<const Eigen::MatrixXd> &density)
                -> std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
            {
                auto jj = j(density);
                auto kk = k(density);
                if (!jj || !kk) return std::unexpected(!jj ? jj.error() : kk.error());
                return std::pair{std::move(*jj), std::move(*kk)};
            };
            return response;
        }

        const auto direct = inputs;
        DHResponseFn coulomb = [direct](const Eigen::Ref<const Eigen::MatrixXd> &density)
            -> std::expected<Eigen::MatrixXd, std::string>
        {
            if (density.rows() != static_cast<Eigen::Index>(direct.nbasis) ||
                density.cols() != static_cast<Eigen::Index>(direct.nbasis))
                return std::unexpected("DH Eq. 41 Coulomb: density dimensions do not match the AO basis.");
            return _compute_2e_j_direct(*direct.shell_pairs, density, direct.nbasis,
                direct.engine, HartreeFock::ERIKernel::Coulomb, 0.0,
                direct.tol_eri, direct.sym_ops);
        };
        DHResponseFn exchange = [direct](const Eigen::Ref<const Eigen::MatrixXd> &density)
            -> std::expected<Eigen::MatrixXd, std::string>
        {
            if (density.rows() != static_cast<Eigen::Index>(direct.nbasis) ||
                density.cols() != static_cast<Eigen::Index>(direct.nbasis))
                return std::unexpected("DH Eq. 41 exchange: density dimensions do not match the AO basis.");
            return _compute_2e_k_direct(*direct.shell_pairs, density, direct.nbasis,
                direct.engine, HartreeFock::ERIKernel::Coulomb, 0.0,
                direct.tol_eri, direct.sym_ops);
        };
        auto response = make_dh_eq41_response_operator(inputs.exact_exchange,
            std::move(coulomb), std::move(exchange), inputs.xc);
        if (!response) return std::unexpected(response.error());
        response->paired_coulomb_exchange = [direct](
            const Eigen::Ref<const Eigen::MatrixXd> &density)
            -> std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
        {
            if (density.rows() != static_cast<Eigen::Index>(direct.nbasis) ||
                density.cols() != static_cast<Eigen::Index>(direct.nbasis))
                return std::unexpected("DH Eq. 41 paired J/K: density dimensions do not match the AO basis.");
            return _compute_2e_jk_direct(*direct.shell_pairs, density, direct.nbasis,
                direct.engine, HartreeFock::ERIKernel::Coulomb, 0.0,
                direct.tol_eri, direct.sym_ops);
        };
        return response;
    }

    std::expected<DHResponseFn, std::string>
    make_dh_eq41_xc_response_callback(const DHEq41XCInputs &inputs)
    {
        if (inputs.molecular_grid == nullptr || inputs.ao_grid == nullptr ||
            inputs.exchange_functional == nullptr || inputs.correlation_functional == nullptr ||
            inputs.ground_density.rows() == 0 ||
            inputs.ground_density.rows() != inputs.ground_density.cols() ||
            inputs.ground_density.rows() != inputs.ao_grid->nbasis())
            return std::unexpected("DH Eq. 41 XC response: invalid fixed-geometry inputs.");
        auto kernel = DFT::prepare_rks_xc_kernel(
            *inputs.molecular_grid, inputs.ao_grid, inputs.ground_density,
            *inputs.exchange_functional, *inputs.correlation_functional);
        if (!kernel) return std::unexpected(kernel.error());
        return DHResponseFn{[kernel = std::move(*kernel)](const Eigen::Ref<const Eigen::MatrixXd> &trial_density)
            -> std::expected<Eigen::MatrixXd, std::string>
        {
            return kernel.apply(trial_density);
        }};
    }

    std::expected<Eigen::MatrixXd, std::string>
    DHEq41ResponseOperator::apply(const Eigen::Ref<const Eigen::MatrixXd> &density) const
    {
        auto channels = apply_channels(density);
        if (!channels) return std::unexpected(channels.error());
        return std::move(channels->total);
    }

    std::expected<DHEq41ResponseOperator::Channels, std::string>
    DHEq41ResponseOperator::apply_channels(const Eigen::Ref<const Eigen::MatrixXd> &density) const
    {
        if (density.rows() != density.cols())
            return std::unexpected("DH Eq. 41 response: density must be square.");
        auto vxc = xc(density);
        if (!vxc || vxc->rows() != density.rows() || vxc->cols() != density.cols())
            return std::unexpected("DH Eq. 41 response: XC channel failed or has wrong dimensions.");
        std::expected<Eigen::MatrixXd, std::string> j =
            std::unexpected("DH Eq. 41 response: Coulomb channel was not evaluated.");
        std::expected<Eigen::MatrixXd, std::string> k =
            std::unexpected("DH Eq. 41 response: exchange channel was not evaluated.");
        if (exact_exchange != 0.0 && paired_coulomb_exchange)
        {
            auto paired = paired_coulomb_exchange(density);
            if (!paired)
                return std::unexpected("DH Eq. 41 response: paired J/K channel failed: " + paired.error());
            j = std::move(paired->first);
            k = std::move(paired->second);
        }
        else
        {
            j = coulomb(density);
            if (exact_exchange != 0.0) k = exchange(density);
        }
        if (!j || j->rows() != density.rows() || j->cols() != density.cols())
            return std::unexpected("DH Eq. 41 response: Coulomb channel failed or has wrong dimensions.");
        Channels out;
        out.coulomb = 4.0 * *j;
        // `density` is the symmetric correction-density test object D' in
        // R(D').  Its adjoint against the physical closed-shell orbital
        // variation delta P=2(Cv X Co^T+Co X^T Cv^T) carries the same factor
        // four as the Coulomb channel.  The HVP itself is linear in D'; the
        // factor belongs to the closed-shell adjoint projection, not libxc.
        out.xc = 4.0 * *vxc;
        out.exchange = Eigen::MatrixXd::Zero(density.rows(), density.cols());
        if (exact_exchange != 0.0)
        {
            if (!k || k->rows() != density.rows() || k->cols() != density.cols())
                return std::unexpected("DH Eq. 41 response: exchange channel failed or has wrong dimensions.");
            // Eq. (41): -a_x [K[D'] + K[D']^T].  For symmetric D', the
            // two contractions are equal but remain explicit here.
            out.exchange.noalias() -= exact_exchange * (*k + k->transpose());
        }
        out.total = out.coulomb + out.exchange + out.xc;
        return out;
    }

    std::expected<DHEq41ResponseDensity, std::string>
    build_dh_eq41_response_density(
        const DHPT2AmplitudeDensity &dprime,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const DHEq41ResponseOperator &response)
    {
        const int nmo = dprime.n_occ + dprime.n_virt;
        if (nmo <= 0 || dprime.dprime_mo.rows() != nmo ||
            dprime.dprime_mo.cols() != nmo || mo_coeff.cols() != nmo)
            return std::unexpected("DH Eq. 41 response: inconsistent D' or MO-coefficient dimensions.");
        DHEq41ResponseDensity out;
        out.dprime_ao.noalias() = mo_coeff * dprime.dprime_mo * mo_coeff.transpose();
        auto applied = response.apply(out.dprime_ao);
        if (!applied) return std::unexpected(applied.error());
        out.response_ao = std::move(*applied);
        return out;
    }

    std::expected<DHPT2AmplitudeDensity, std::string>
    build_dh_pt2_amplitude_density(
        const HartreeFock::Correlation::RMP2Result &result,
        double c_pt2, DHTildeAmplitudeStorage storage)
    {
        const int no = result.n_occ;
        const int nv = result.n_virt;
        if (no <= 0 || nv <= 0 || !std::isfinite(c_pt2))
            return std::unexpected("DH PT2 amplitudes: invalid dimensions or PT2 scale.");
        const std::size_t need = static_cast<std::size_t>(no) * no * nv * nv;
        if (!result.has_t2())
            return std::unexpected("DH PT2 amplitudes: stored T2 dimensions are inconsistent.");

        DHPT2AmplitudeDensity out;
        out.n_occ = no;
        out.n_virt = nv;
        out.storage = storage;
        out.source_pt2 = &result;
        out.c_pt2 = c_pt2;
        if (storage == DHTildeAmplitudeStorage::Materialized)
            out.t_tilde.assign(need, 0.0);
        out.dprime_oo = Eigen::MatrixXd::Zero(no, no);
        out.dprime_vv = Eigen::MatrixXd::Zero(nv, nv);

        // Eq. (39). c_PT2 belongs to the derivative correction, so scale the
        // amplitude-linear tilde tensor here and all density products below
        // use one scaled and one unscaled amplitude.
        for (int i = 0; i < no; ++i)
            for (int j = 0; j < no; ++j)
                for (int a = 0; a < nv; ++a)
                    for (int b = 0; b < nv; ++b)
                        if (storage == DHTildeAmplitudeStorage::Materialized)
                            out.t_tilde[idx(i, j, a, b, no, nv)] = c_pt2 * 2.0 /
                                static_cast<double>(1 + (i == j)) *
                                (2.0 * result.t2_at(i,j,a,b) - result.t2_at(i,j,b,a));

        // Eq. (37): D'_ij = -sum_k (1+delta_ik) tr(t~^(ik) t^(kj)).
        // The two virtual panels have different composite-pair orientation:
        // tilde is [a,b] at (i,k), while the unscaled partner is [b,a] at
        // (k,j).  Read both bounded panels explicitly; this is the natural
        // recoverable-source access pattern, rather than scalar t2_at calls.
        out.dprime_oo.setZero();
        for (int i=0;i<no;++i) for (int j=0;j<no;++j) for (int k=0;k<no;++k)
        {
            auto left=out.read_pair_tile(i*nv,k*nv,nv,nv);
            auto right=HartreeFock::Correlation::read_rmp2_t2_pair_tile(
                result,k*nv,j*nv,nv,nv);
            if (!left) return std::unexpected(left.error());
            if (!right) return std::unexpected(right.error());
            for (int a=0;a<nv;++a) for (int b=0;b<nv;++b)
                out.dprime_oo(i,j) -= (1+(i==k))*
                    left->values[static_cast<std::size_t>(a)*nv+b]*
                    right->values[static_cast<std::size_t>(b)*nv+a];
        }

        // Eq. (38): D'_ab = sum_{i<=j}(t~_ij t_ij^T + t~_ij^T t_ij)_ab.
        // Both operands are the (i,j) occupied-pair panel, so this keeps a
        // single bounded tilde tile and raw T2 tile live per occupied pair.
        for (int i = 0; i < no; ++i)
            for (int j = i; j < no; ++j)
            {
                auto left=out.read_pair_tile(i*nv,j*nv,nv,nv);
                auto right=HartreeFock::Correlation::read_rmp2_t2_pair_tile(
                    result,i*nv,j*nv,nv,nv);
                if (!left) return std::unexpected(left.error());
                if (!right) return std::unexpected(right.error());
                for (int a = 0; a < nv; ++a)
                    for (int b = 0; b < nv; ++b)
                        for (int k = 0; k < nv; ++k)
                        {
                            out.dprime_vv(a,b) += left->values[static_cast<std::size_t>(a)*nv+k]*
                                right->values[static_cast<std::size_t>(b)*nv+k];
                            out.dprime_vv(a,b) += left->values[static_cast<std::size_t>(k)*nv+a]*
                                right->values[static_cast<std::size_t>(k)*nv+b];
                        }
            }

        out.dprime_mo = Eigen::MatrixXd::Zero(no + nv, no + nv);
        out.dprime_mo.topLeftCorner(no, no) = out.dprime_oo;
        out.dprime_mo.bottomRightCorner(nv, nv) = out.dprime_vv;
        return out;
    }

    std::expected<DHMolecularERIBlocks, std::string>
    build_dh_molecular_eri_blocks(const std::vector<double> &mo_eri, int no, int nv)
    {
        const int n=no+nv;
        const std::size_t n4=static_cast<std::size_t>(n)*n*n*n;
        if (no<=0 || nv<=0 || mo_eri.size()!=n4)
            return std::unexpected("DH MO-ERI blocks: invalid occupied/virtual dimensions or dense tensor extent.");
        DHMolecularERIBlocks out;
        out.n_occ=no; out.n_virt=nv; out.n_occ_2=no; out.n_virt_2=nv;
        out.ovov.resize(static_cast<std::size_t>(no)*nv*no*nv);
        out.vvov.resize(static_cast<std::size_t>(nv)*nv*no*nv);
        out.ooov.resize(static_cast<std::size_t>(no)*no*no*nv);
        out.ovvv.resize(static_cast<std::size_t>(no)*nv*nv*nv);
        out.ovoo.resize(static_cast<std::size_t>(no)*nv*no*no);
        for(int i=0;i<no;++i) for(int a=0;a<nv;++a) for(int j=0;j<no;++j) for(int b=0;b<nv;++b)
            out.ovov[((static_cast<std::size_t>(i)*nv+a)*no+j)*nv+b]=mo_eri[eri_idx(i,no+a,j,no+b,n)];
        for(int a=0;a<nv;++a) for(int b=0;b<nv;++b) for(int i=0;i<no;++i) for(int c=0;c<nv;++c)
            out.vvov[((static_cast<std::size_t>(a)*nv+b)*no+i)*nv+c]=mo_eri[eri_idx(no+a,no+b,i,no+c,n)];
        for(int i=0;i<no;++i) for(int j=0;j<no;++j) for(int k=0;k<no;++k) for(int a=0;a<nv;++a)
            out.ooov[((static_cast<std::size_t>(i)*no+j)*no+k)*nv+a]=mo_eri[eri_idx(i,j,k,no+a,n)];
        for(int i=0;i<no;++i) for(int a=0;a<nv;++a) for(int b=0;b<nv;++b) for(int c=0;c<nv;++c)
            out.ovvv[((static_cast<std::size_t>(i)*nv+a)*nv+b)*nv+c]=mo_eri[eri_idx(i,no+a,no+b,no+c,n)];
        for(int i=0;i<no;++i) for(int a=0;a<nv;++a) for(int j=0;j<no;++j) for(int k=0;k<no;++k)
            out.ovoo[((static_cast<std::size_t>(i)*nv+a)*no+j)*no+k]=mo_eri[eri_idx(i,no+a,j,k,n)];
        return out;
    }

    std::expected<DHPairCoefficientGradient, std::string>
    build_dh_pair_coefficient_gradient(const DHPT2AmplitudeDensity &amplitudes,
        const std::vector<double> &mo_eri, int reduction_tile)
    {
        const int no=amplitudes.n_occ, nv=amplitudes.n_virt, n=no+nv;
        if (no<=0 || nv<=0 || reduction_tile<=0 ||
            !amplitudes.has_tilde_storage() ||
            mo_eri.size()!=static_cast<std::size_t>(n)*n*n*n)
            return std::unexpected("DH pair coefficient gradient: invalid dimensions or reduction tile.");
        const std::array<int,4> dimensions{no,nv,no,nv};
        DHPairCoefficientGradient out;
        out.total=Eigen::MatrixXd::Zero(n,n);
        for (int slot=0; slot<4; ++slot)
        {
            // Substitute the differentiated index q before reduction. The
            // three remaining indices r enumerate the other coefficient
            // slots, not all ijab for each orbital direction.
            std::size_t count=1;
            for (int s=0; s<4; ++s) if (s!=slot) count*=dimensions[s];
            const auto unpack=[&](std::size_t r, int q) {
                std::array<int,4> x{};
                for (int s=3; s>=0; --s)
                    if (s!=slot) { x[s]=r%dimensions[s]; r/=dimensions[s]; }
                x[slot]=q;
                return x;
            };
            out.slots[slot]=tiled_product(n,dimensions[slot],count,reduction_tile,
                [&](int p, std::size_t r) {
                    auto x=unpack(r,0);
                    x[1]+=no; x[3]+=no; x[slot]=p;
                    return mo_eri[eri_idx(x[0],x[1],x[2],x[3],n)];
                },
                [&](std::size_t r, int q) {
                    const auto x=unpack(r,q);
                    return (1+(x[0]==x[2]))*amplitudes.tilde(x[0],x[2],x[1],x[3]);
                });
            if (slot%2==0) out.total.leftCols(no)+=out.slots[slot];
            else out.total.rightCols(nv)+=out.slots[slot];
        }
        if (!out.total.allFinite())
            return std::unexpected("DH pair coefficient gradient: nonfinite contraction.");
        return out;
    }

    std::expected<DHPairCoefficientGradient, std::string>
    build_dh_pair_coefficient_gradient(const DHPT2AmplitudeDensity &amplitudes,
        const DHMolecularERIBlocks &b, int reduction_tile)
    {
        const int no=amplitudes.n_occ, nv=amplitudes.n_virt, n=no+nv;
        const std::size_t novov=static_cast<std::size_t>(no)*nv*no*nv;
        if (no<=0 || nv<=0 || reduction_tile<=0 || b.n_occ!=no || b.n_virt!=nv || b.n_occ_2!=no || b.n_virt_2!=nv ||
            !amplitudes.has_tilde_storage() || b.ovov.size()!=novov ||
            b.vvov.size()!=static_cast<std::size_t>(nv)*nv*no*nv ||
            b.ooov.size()!=static_cast<std::size_t>(no)*no*no*nv ||
            b.ovvv.size()!=static_cast<std::size_t>(no)*nv*nv*nv ||
            b.ovoo.size()!=static_cast<std::size_t>(no)*nv*no*no)
            return std::unexpected("DH pair coefficient gradient: invalid typed MO-ERI sectors.");
        const auto ovov=[&](int i,int a,int j,int c)
        { return b.ovov[((static_cast<std::size_t>(i)*nv+a)*no+j)*nv+c]; };
        const auto vvov=[&](int a,int q,int j,int c)
        { return b.vvov[((static_cast<std::size_t>(a)*nv+q)*no+j)*nv+c]; };
        const auto ooov=[&](int i,int q,int j,int c)
        { return b.ooov[((static_cast<std::size_t>(i)*no+q)*no+j)*nv+c]; };
        const auto ovvv=[&](int i,int a,int q,int c)
        { return b.ovvv[((static_cast<std::size_t>(i)*nv+a)*nv+q)*nv+c]; };
        const auto ovoo=[&](int i,int a,int j,int q)
        { return b.ovoo[((static_cast<std::size_t>(i)*nv+a)*no+j)*no+q]; };
        DHPairCoefficientGradient out;
        out.total=Eigen::MatrixXd::Zero(n,n);
        out.slots[0]=Eigen::MatrixXd::Zero(n,no);
        out.slots[1]=Eigen::MatrixXd::Zero(n,nv);
        out.slots[2]=Eigen::MatrixXd::Zero(n,no);
        out.slots[3]=Eigen::MatrixXd::Zero(n,nv);
        // This is the literal four-coefficient derivative of Eq. (47).  The
        // typed production route consumes each bounded tilde pair tile once,
        // then scatters its four coefficient variations directly into their
        // named slots.  No scalar amplitude accessor or materialized tilde
        // tensor is part of the contraction.
        const auto streamed=amplitudes.for_each_pair_tile(128,[&](const auto &tile)
        {
            for (int ip=0;ip<tile.rows;++ip)
                for (int iq=0;iq<tile.cols;++iq)
                {
                    const int p=tile.p0+ip, q=tile.q0+iq;
                    const int i=p/nv, a=p%nv, j=q/nv, b=q%nv;
                    const double theta=(1+(i==j))*
                        tile.values[static_cast<std::size_t>(ip)*tile.cols+iq];
                    for (int r=0;r<n;++r)
                    {
                        out.slots[0](r,i) += theta*(r<no ? ovov(r,a,j,b) : vvov(r-no,a,j,b));
                        out.slots[1](r,a) += theta*(r<no ? ooov(i,r,j,b) : ovov(i,r-no,j,b));
                        out.slots[2](r,j) += theta*(r<no ? ovov(i,a,r,b) : ovvv(i,a,r-no,b));
                        out.slots[3](r,b) += theta*(r<no ? ovoo(i,a,j,r) : ovov(i,a,j,r-no));
                    }
                }
            return true;
        });
        if(!streamed) return std::unexpected(streamed.error());
        out.total.leftCols(no)=out.slots[0]+out.slots[2];
        out.total.rightCols(nv)=out.slots[1]+out.slots[3];
        if(!out.total.allFinite()) return std::unexpected("DH pair coefficient gradient: nonfinite typed contraction.");
        return out;
    }

    std::expected<DHEq40AmplitudeRHS, std::string>
    build_dh_eq40_amplitude_rhs(
        const HartreeFock::Correlation::RMP2Result &result,
        const DHPT2AmplitudeDensity &amplitudes,
        const std::vector<double> &mo_eri,
        double c_pt2,
        bool include_legacy_internal)
    {
        const int no = result.n_occ;
        const int nv = result.n_virt;
        const int nmo = no + nv;
        const std::size_t nt = static_cast<std::size_t>(no) * no * nv * nv;
        const std::size_t ne = static_cast<std::size_t>(nmo) * nmo * nmo * nmo;
        if (no <= 0 || nv <= 0 || !std::isfinite(c_pt2) || !result.has_t2() ||
            amplitudes.n_occ != no || amplitudes.n_virt != nv ||
            !amplitudes.has_tilde_storage() || mo_eri.size() != ne)
            return std::unexpected("DH Eq. 40 RHS: inconsistent amplitudes or MO ERI dimensions.");

        DHEq40AmplitudeRHS out;
        auto pair = build_dh_pair_coefficient_gradient(amplitudes, mo_eri);
        if (!pair) return std::unexpected(pair.error());
        out.pair_coefficients = std::move(*pair);
        out.three_external = out.pair_coefficients.total.bottomLeftCorner(nv,no) -
            out.pair_coefficients.total.topRightCorner(no,nv).transpose();
        out.internal_same_spin_exchange = Eigen::MatrixXd::Zero(nv, no);
        out.internal_opposite_spin_direct = Eigen::MatrixXd::Zero(nv, no);
        out.three_internal = Eigen::MatrixXd::Zero(nv, no);
        for (int a = 0; a < nv; ++a)
            for (int i = 0; i < no; ++i)
            {
                // The excluded internal bracket is available only for
                // standalone reference tests, never evaluated by production.
                if (!include_legacy_internal) continue;
                for (int k = 0; k < no; ++k)
                    for (int l = 0; l < no; ++l)
                        for (int b = 0; b < nv; ++b)
                        {
                            const int bp = no + b;
                            const double scaled_t = c_pt2 * result.t2_at(k,l,a,b);
                            // Eq. (22) -> Eq. (40), retained literally:
                            // same-spin exchange and opposite-spin direct.
                            out.internal_same_spin_exchange(a, i) -= scaled_t *
                                mo_eri[eri_idx(k, i, l, bp, nmo)];
                            out.internal_opposite_spin_direct(a, i) += scaled_t *
                                mo_eri[eri_idx(k, bp, l, i, nmo)];
                        }
            }
        out.three_internal = out.internal_same_spin_exchange + out.internal_opposite_spin_direct;
        out.total = out.three_external + out.three_internal;
        return out;
    }

    std::expected<DHEq40AmplitudeRHS, std::string>
    build_dh_eq40_amplitude_rhs(
        const HartreeFock::Correlation::RMP2Result &result,
        const DHPT2AmplitudeDensity &amplitudes,
        const DHMolecularERIBlocks &eri_blocks,
        double c_pt2,
        bool include_legacy_internal)
    {
        const int no=result.n_occ, nv=result.n_virt;
        const std::size_t nt=static_cast<std::size_t>(no)*no*nv*nv;
        if (no<=0 || nv<=0 || !std::isfinite(c_pt2) || !result.has_t2() ||
            amplitudes.n_occ!=no || amplitudes.n_virt!=nv || include_legacy_internal)
            return std::unexpected("DH Eq. 40 typed RHS: invalid inputs or unsupported legacy-internal bracket.");
        auto pair=build_dh_pair_coefficient_gradient(amplitudes,eri_blocks);
        if(!pair) return std::unexpected(pair.error());
        DHEq40AmplitudeRHS out;
        out.pair_coefficients=std::move(*pair);
        out.three_external=out.pair_coefficients.total.bottomLeftCorner(nv,no)-
            out.pair_coefficients.total.topRightCorner(no,nv).transpose();
        out.internal_same_spin_exchange=Eigen::MatrixXd::Zero(nv,no);
        out.internal_opposite_spin_direct=Eigen::MatrixXd::Zero(nv,no);
        out.three_internal=Eigen::MatrixXd::Zero(nv,no);
        out.total=out.three_external;
        return out;
    }

    std::expected<DHLagrangianRHS, std::string>
    build_dh_lagrangian_rhs(
        const DHEq41ResponseDensity &eq41,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt,
        const DHEq40AmplitudeRHS &amplitude,
        DHRHSConvention convention)
    {
        const Eigen::Index nao = c_occ.rows();
        const Eigen::Index no = c_occ.cols();
        const Eigen::Index nv = c_virt.cols();
        if (nao == 0 || c_virt.rows() != nao || eq41.response_ao.rows() != nao ||
            eq41.response_ao.cols() != nao || amplitude.three_external.rows() != nv ||
            amplitude.three_external.cols() != no || amplitude.three_internal.rows() != nv ||
            amplitude.three_internal.cols() != no || amplitude.total.rows() != nv ||
            amplitude.total.cols() != no)
            return std::unexpected("DH Eq. 40 RHS: incompatible AO response, orbitals, or amplitude blocks.");

        DHLagrangianRHS out;
        out.response_ai.noalias() = c_virt.transpose() * eq41.response_ao * c_occ;
        out.three_external_ai = amplitude.three_external;
        out.internal_same_spin_exchange_ai = amplitude.internal_same_spin_exchange;
        out.internal_opposite_spin_direct_ai = amplitude.internal_opposite_spin_direct;
        out.three_internal_ai = amplitude.three_internal;
        out.included_internal_ai = amplitude.three_internal;
        if (convention == DHRHSConvention::LiteralEq47)
            out.included_internal_ai.setZero();
        out.amplitude_ai = out.three_external_ai + out.included_internal_ai;
        out.total_ai = out.response_ai + out.amplitude_ai;
        return out;
    }

    std::expected<DHRelaxedDifferenceDensity, std::string>
    build_dh_relaxed_difference_density(
        const DHPT2AmplitudeDensity &dprime,
        const Eigen::Ref<const Eigen::MatrixXd> &z_ai)
    {
        const int no = dprime.n_occ;
        const int nv = dprime.n_virt;
        const int nmo = no + nv;
        if (no <= 0 || nv <= 0 || dprime.dprime_mo.rows() != nmo ||
            dprime.dprime_mo.cols() != nmo || z_ai.rows() != nv || z_ai.cols() != no)
            return std::unexpected("DH Eq. 28 relaxed density: incompatible D' or Z_ai dimensions.");

        DHRelaxedDifferenceDensity out;
        out.z_ai = z_ai;
        out.raw_mo = dprime.dprime_mo;
        out.raw_mo.bottomLeftCorner(nv, no) = z_ai;

        // For a symmetric M, <Z_vo,M> = <1/2 Z_vo + 1/2 Z_ov,M>.
        // Keep this adapter separate: the raw Eq. (28) matrix is not symmetric.
        out.symmetric_mo = dprime.dprime_mo;
        out.symmetric_mo.bottomLeftCorner(nv, no) = 0.5 * z_ai;
        out.symmetric_mo.topRightCorner(no, nv) = 0.5 * z_ai.transpose();
        return out;
    }

    std::expected<DHEq27HessianAction, std::string>
    apply_dh_eq27_hessian(
        const Eigen::Ref<const Eigen::MatrixXd> &z_ai,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt,
        const Eigen::Ref<const Eigen::VectorXd> &orbital_energies,
        const DHEq41ResponseOperator &response)
    {
        const Eigen::Index nao = c_occ.rows();
        const Eigen::Index no = c_occ.cols();
        const Eigen::Index nv = c_virt.cols();
        if (nao == 0 || c_virt.rows() != nao || z_ai.rows() != nv || z_ai.cols() != no ||
            orbital_energies.size() != no + nv || !z_ai.allFinite() || !c_occ.allFinite() ||
            !c_virt.allFinite() || !orbital_energies.allFinite() || !response.coulomb || !response.xc ||
            !std::isfinite(response.exact_exchange) || response.exact_exchange<0 ||
            (response.exact_exchange!=0 && !response.exchange))
            return std::unexpected("DH Eq. 27 Hessian: incompatible Z_ai, orbitals, or orbital energies.");

        DHEq27HessianAction out;
        out.raw_z_ao.noalias() = c_virt * z_ai * c_occ.transpose();
        // Eq. (27) is an orbital Hessian, not the Eq. (41) D' response.
        // A non-metric orbital rotation z_ai changes the *closed-shell
        // total density* by delta P = 2(Cv z Co^T + Co z^T Cv^T).  Feeding
        // the raw Cv z Co^T matrix into R(D') misses this symmetrization and
        // its factor of two, most visibly in the XC Hessian channel.
        const Eigen::MatrixXd delta_density = 2.0 * (out.raw_z_ao + out.raw_z_ao.transpose());
        auto coulomb = response.coulomb(delta_density);
        if (!coulomb) return std::unexpected("DH Eq. 27 Coulomb: "+coulomb.error());
        auto xc = response.xc(delta_density);
        if (!xc) return std::unexpected("DH Eq. 27 XC: "+xc.error());
        if (coulomb->rows() != nao || coulomb->cols() != nao || xc->rows() != nao || xc->cols() != nao)
            return std::unexpected("DH Eq. 27 Hessian: Coulomb or XC orbital-density response has wrong dimensions.");
        if (!coulomb->allFinite() || !xc->allFinite())
            return std::unexpected("DH Eq. 27 Hessian: nonfinite Coulomb or XC response.");
        const auto transform_ai = [&c_occ, &c_virt](const Eigen::MatrixXd &ao)
        { return c_virt.transpose() * ao * c_occ; };
        out.coulomb_ai = transform_ai(*coulomb);
        out.xc_ai = transform_ai(*xc);
        out.exchange_ai = Eigen::MatrixXd::Zero(nv, no);
        if (response.exact_exchange != 0.0)
        {
            auto exchange = response.exchange(delta_density);
            if (!exchange) return std::unexpected("DH Eq. 27 exchange: "+exchange.error());
            if (exchange->rows() != nao || exchange->cols() != nao || !exchange->allFinite())
                return std::unexpected("DH Eq. 27 Hessian: exchange orbital-density response failed.");
            out.exchange_ai.noalias() = -0.5 * response.exact_exchange * transform_ai(*exchange);
        }
        out.response_ai = out.coulomb_ai + out.exchange_ai + out.xc_ai;
        out.orbital_energy_ai = Eigen::MatrixXd::Zero(nv, no);
        for (Eigen::Index a = 0; a < nv; ++a)
            for (Eigen::Index i = 0; i < no; ++i)
                out.orbital_energy_ai(a, i) =
                    (orbital_energies(no + a) - orbital_energies(i)) * z_ai(a, i);
        out.total_ai = out.orbital_energy_ai + out.response_ai;
        if (!out.total_ai.allFinite()) return std::unexpected("DH Eq. 27 Hessian: nonfinite total action.");
        return out;
    }

    std::expected<DHEq42_43EnergyWeightedDensity, std::string>
    build_dh_eq42_43_energy_weighted_density(
        const DHRelaxedDifferenceDensity &relaxed,
        const HartreeFock::Correlation::RMP2Result &result,
        const DHPT2AmplitudeDensity &amplitudes,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const Eigen::Ref<const Eigen::VectorXd> &orbital_energies,
        const std::vector<double> &mo_eri,
        const DHEq41ResponseOperator &response,
        bool include_legacy_pair)
    {
        const int no = result.n_occ;
        const int nv = result.n_virt;
        const int nmo = no + nv;
        const std::size_t nt = static_cast<std::size_t>(no) * no * nv * nv;
        const std::size_t ne = static_cast<std::size_t>(nmo) * nmo * nmo * nmo;
        if (no <= 0 || nv <= 0 || !result.has_t2() || amplitudes.n_occ != no ||
            amplitudes.n_virt != nv || !amplitudes.has_tilde_storage() ||
            relaxed.raw_mo.rows() != nmo || relaxed.raw_mo.cols() != nmo ||
            mo_coeff.cols() != nmo || orbital_energies.size() != nmo ||
            (include_legacy_pair && mo_eri.size() != ne))
            return std::unexpected("DH Eq. 42-43 density: incompatible densities, orbitals, amplitudes, or MO ERIs.");

        // After Eq. (28), the paper explicitly symmetrizes D before forming
        // the energy-weighted density.  R(D)_ij in Eq. (42) is therefore the
        // response to D' + 1/2(Z_vo + Z_ov), not to raw D' + Z_vo.
        const Eigen::MatrixXd relaxed_ao =
            mo_coeff * relaxed.symmetric_mo * mo_coeff.transpose();
        auto response_ao = response.apply(relaxed_ao);
        if (!response_ao) return std::unexpected(response_ao.error());
        const Eigen::MatrixXd response_mo = mo_coeff.transpose() * *response_ao * mo_coeff;

        DHEq42_43EnergyWeightedDensity out;
        out.response_oo = -0.5 * response_mo.topLeftCorner(no, no);
        out.orbital_oo = Eigen::MatrixXd::Zero(no, no);
        out.amplitude_oo = Eigen::MatrixXd::Zero(no, no);
        out.orbital_vv = Eigen::MatrixXd::Zero(nv, nv);
        out.amplitude_vv = Eigen::MatrixXd::Zero(nv, nv);
        for (int i = 0; i < no; ++i)
            for (int j = 0; j < no; ++j)
            {
                out.orbital_oo(i,j) = -0.5 * relaxed.raw_mo(i,j) *
                    (orbital_energies(i) + orbital_energies(j));
                if (!include_legacy_pair) continue;
                for (int k = 0; k < no; ++k)
                    for (int a = 0; a < nv; ++a)
                        for (int b = 0; b < nv; ++b)
                            out.amplitude_oo(i,j) -= 0.5 *
                                amplitudes.tilde(j,k,a,b) *
                                mo_eri[eri_idx(i,no+a,k,no+b,nmo)];
            }
        for (int a = 0; a < nv; ++a)
            for (int b = 0; b < nv; ++b)
            {
                out.orbital_vv(a,b) = -0.5 * relaxed.raw_mo(no+a,no+b) *
                    (orbital_energies(no+a) + orbital_energies(no+b));
                if (!include_legacy_pair) continue;
                for (int i = 0; i < no; ++i)
                    for (int j = i; j < no; ++j)
                        for (int c = 0; c < nv; ++c)
                            out.amplitude_vv(a,b) -=
                                mo_eri[eri_idx(i,no+a,j,no+c,nmo)] *
                                amplitudes.tilde(i,j,b,c) /
                                static_cast<double>(1 + (i == j));
            }
        out.w_oo = out.response_oo + out.orbital_oo + out.amplitude_oo;
        out.w_vv = out.orbital_vv + out.amplitude_vv;
        return out;
    }

    std::expected<DHEq44_45EnergyWeightedDensity, std::string>
    build_dh_eq44_45_energy_weighted_density(
        const DHRelaxedDifferenceDensity &relaxed,
        const HartreeFock::Correlation::RMP2Result &result,
        const DHPT2AmplitudeDensity &amplitudes,
        const Eigen::Ref<const Eigen::VectorXd> &orbital_energies,
        const std::vector<double> &mo_eri,
        bool include_legacy_pair)
    {
        const int no = result.n_occ;
        const int nv = result.n_virt;
        const int nmo = no + nv;
        const std::size_t nt = static_cast<std::size_t>(no) * no * nv * nv;
        const std::size_t ne = static_cast<std::size_t>(nmo) * nmo * nmo * nmo;
        if (no <= 0 || nv <= 0 || !result.has_t2() || amplitudes.n_occ != no ||
            amplitudes.n_virt != nv || !amplitudes.has_tilde_storage() ||
            relaxed.z_ai.rows() != nv || relaxed.z_ai.cols() != no ||
            orbital_energies.size() != nmo ||
            (include_legacy_pair && mo_eri.size() != ne))
            return std::unexpected("DH Eq. 44-45 density: incompatible Z_ai, amplitudes, orbital energies, or MO ERIs.");

        DHEq44_45EnergyWeightedDensity out;
        out.w_ia = Eigen::MatrixXd::Zero(no, nv);
        out.w_ai = Eigen::MatrixXd::Zero(nv, no);
        for (int i = 0; i < no; ++i)
            for (int a = 0; a < nv; ++a)
            {
                out.w_ai(a,i) = -orbital_energies(i) * relaxed.z_ai(a,i);
                if (!include_legacy_pair) continue;
                for (int k = 0; k < no; ++k)
                    for (int j = 0; j < no; ++j)
                        for (int b = 0; b < nv; ++b)
                            out.w_ia(i,a) -= amplitudes.tilde(k,j,a,b) *
                                mo_eri[eri_idx(k,i,j,no+b,nmo)];
            }
        return out;
    }

    std::expected<DHEq47PairMetricOverlapDensity, std::string>
    build_dh_eq47_pair_metric_overlap_density(
        const HartreeFock::Correlation::RMP2Result &result,
        const DHPT2AmplitudeDensity &amplitudes,
        const std::vector<double> &mo_eri)
    {
        const int no = result.n_occ;
        const int nv = result.n_virt;
        const int nmo = no + nv;
        const std::size_t nt = static_cast<std::size_t>(no) * no * nv * nv;
        const std::size_t ne = static_cast<std::size_t>(nmo) * nmo * nmo * nmo;
        if (no <= 0 || nv <= 0 || amplitudes.n_occ != no || amplitudes.n_virt != nv ||
            !amplitudes.has_tilde_storage() || mo_eri.size() != ne)
            return std::unexpected("DH Eq. 47 pair metric overlap: incompatible amplitudes or MO ERIs.");

        auto coefficients = build_dh_pair_coefficient_gradient(amplitudes, mo_eri);
        if (!coefficients) return std::unexpected(coefficients.error());
        return build_dh_eq47_pair_metric_overlap_density(*coefficients, no, nv);
    }

    std::expected<DHEq47PairMetricOverlapDensity, std::string>
    build_dh_eq47_pair_metric_overlap_density(
        const DHPairCoefficientGradient &coefficients, int no, int nv)
    {
        const int n=no+nv;
        const auto &g=coefficients.total;
        if (no<=0 || nv<=0 || g.rows()!=n || g.cols()!=n || !g.allFinite())
            return std::unexpected("DH Eq. 47 pair metric overlap: invalid coefficient gradient.");
        // dE=G:U; insert U_oo=U_vv=-S/2, U_ov=-S_ov, U_vo=0.
        // Do not symmetrize G or infer any equality between coefficient slots.
        DHEq47PairMetricOverlapDensity out;
        out.w_oo=-0.5*g.topLeftCorner(no,no);
        out.w_vv=-0.5*g.bottomRightCorner(nv,nv);
        out.w_ia=-g.topRightCorner(no,nv);
        out.w_ai=Eigen::MatrixXd::Zero(nv,no);
        return out;
    }

    std::expected<DHOverlapDensity, std::string>
    build_dh_overlap_density_adapter(
        const DHEq42_43EnergyWeightedDensity &diagonal,
        const DHEq44_45EnergyWeightedDensity &off_diagonal)
    {
        const Eigen::Index no = diagonal.w_oo.rows();
        const Eigen::Index nv = diagonal.w_vv.rows();
        if (no <= 0 || nv <= 0 || diagonal.w_oo.cols() != no || diagonal.w_vv.cols() != nv ||
            off_diagonal.w_ia.rows() != no || off_diagonal.w_ia.cols() != nv ||
            off_diagonal.w_ai.rows() != nv || off_diagonal.w_ai.cols() != no)
            return std::unexpected("DH overlap-density adapter: incompatible Eq. 42-45 block dimensions.");

        DHOverlapDensity out;
        out.raw_mo = Eigen::MatrixXd::Zero(no + nv, no + nv);
        out.raw_mo.topLeftCorner(no, no) = diagonal.w_oo;
        out.raw_mo.topRightCorner(no, nv) = off_diagonal.w_ia;
        out.raw_mo.bottomLeftCorner(nv, no) = off_diagonal.w_ai;
        out.raw_mo.bottomRightCorner(nv, nv) = diagonal.w_vv;
        out.symmetric_mo = 0.5 * (out.raw_mo + out.raw_mo.transpose());
        return out;
    }

    DHPairChannel make_dh_eq47_pair_channel(
        const DHPT2AmplitudeDensity &amplitudes, const Eigen::MatrixXd &mo_coeff)
    {
        const int no=amplitudes.n_occ, nv=amplitudes.n_virt;
        DHPairChannel channel{no,nv,no,nv,&mo_coeff,&mo_coeff,{}};
        channel.fill_amplitudes=[&amplitudes,no,nv](int i0,int itile,double *out)
        {
            // One occupied row at a time, so the extra memory is one row's
            // tile. A failed read becomes NaN, which every consumer refuses.
            const std::size_t row=static_cast<std::size_t>(nv)*no*nv;
            for (int il=0; il<itile; ++il)
            {
                const int i=i0+il;
                double *dst=out+static_cast<std::size_t>(il)*row;
                const auto tile=amplitudes.read_pair_tile(i*nv,0,nv,no*nv);
                if (!tile)
                {
                    std::fill_n(dst,row,std::numeric_limits<double>::quiet_NaN());
                    continue;
                }
                for (int a=0; a<nv; ++a) for (int j=0; j<no; ++j) for (int b=0; b<nv; ++b)
                {
                    const std::size_t at=(static_cast<std::size_t>(a)*no+j)*nv+b;
                    dst[at]=(1+(i==j))*tile->values[at];
                }
            }
        };
        return channel;
    }

    std::expected<void, std::string>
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

    std::expected<void, std::string>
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

    std::expected<DHEq46_47TwoParticleDensity, std::string>
    build_dh_eq46_47_two_particle_density(
        const DHRelaxedDifferenceDensity &relaxed,
        const DHPT2AmplitudeDensity &amplitudes,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_density_ao,
        double exact_exchange)
    {
        const int no = amplitudes.n_occ;
        const int nv = amplitudes.n_virt;
        const int nmo = no + nv;
        const Eigen::Index nao = mo_coeff.rows();
        if (!std::isfinite(exact_exchange) || exact_exchange < 0.0)
            return std::unexpected("DH Eq. 46-47 density: invalid exact-exchange coefficient.");
        if (no <= 0 || nv <= 0 || nao <= 0 || mo_coeff.cols() != nmo ||
            !amplitudes.has_tilde_storage() || relaxed.symmetric_mo.rows() != nmo ||
            relaxed.symmetric_mo.cols() != nmo || ground_density_ao.rows() != nao ||
            ground_density_ao.cols() != nao)
            return std::unexpected("DH Eq. 46-47 density: incompatible relaxed density, amplitudes, orbitals, or ground density.");

        // Eq. (46), correction only: its 1/2 P P - 1/4 P P terms are the
        // SCF reference and deliberately do not enter the PT2 correction.
        // The separable term differentiates D:F_KS, so it must retain the
        // hybrid coefficient in F_KS=h+J[P]-a_x K[P]/2+V_XC[P]. This also
        // applies to the Z-dependent part of D. Eq. (47) is unscaled by a_x,
        // and is streamed by the direct derivative consumer: its AO pair
        // order (mu nu | ka ta) is C_mu,i C_nu,a C_ka,j C_ta,b t~_ab^ij, the
        // MP2 (ia|jb) pairing exactly as printed in the paper. t_tilde
        // already carries c_PT2; the explicit (1+delta_ij) is paper-defined.
        DHEq46_47TwoParticleDensity out;
        out.n_ao = static_cast<int>(nao);
        out.ground_density_ao = ground_density_ao;
        out.exact_exchange = exact_exchange;
        out.relaxed_difference_ao.noalias() =
            mo_coeff * relaxed.symmetric_mo * mo_coeff.transpose();
        return out;
    }

    std::expected<DHEq33NonXCGradient, std::string>
    build_dh_eq33_direct_non_xc_gradient(
        const Eigen::Ref<const Eigen::MatrixXd> &relaxed_ao,
        const Eigen::Ref<const Eigen::MatrixXd> &overlap_ao,
        const DHEq33TwoParticleSource &source,
        const DHEq33NonXCDerivatives &derivatives)
    {
        if (!derivatives.direct_one_electron_overlap || !derivatives.direct_two_electron || !source.well_formed() ||
            relaxed_ao.rows() != source.n_ao || relaxed_ao.cols() != source.n_ao ||
            overlap_ao.rows() != source.n_ao || overlap_ao.cols() != source.n_ao)
            return std::unexpected("DH Eq. 33 non-XC gradient: incompatible densities, source, or derivative callbacks.");
        auto one = derivatives.direct_one_electron_overlap(relaxed_ao, overlap_ao);
        if (!one || one->one_electron.size() <= 0 || one->overlap.size() != one->one_electron.size() ||
            !one->one_electron.allFinite() || !one->overlap.allFinite())
            return std::unexpected("DH Eq. 33 non-XC gradient: direct h/S contraction failed or has invalid dimensions.");
        auto two = derivatives.direct_two_electron(source);
        if (!two || two->separable.size() != one->one_electron.size() ||
            two->nonseparable.size() != one->one_electron.size() ||
            !two->separable.allFinite() || !two->nonseparable.allFinite())
            return std::unexpected("DH Eq. 33 non-XC gradient: direct ERI contraction failed or has invalid dimensions.");
        DHEq33NonXCGradient out;
        out.one_electron = std::move(one->one_electron);
        out.overlap = std::move(one->overlap);
        out.two_electron_separable = std::move(two->separable);
        out.two_electron_nonseparable = std::move(two->nonseparable);
        out.two_electron = out.two_electron_separable + out.two_electron_nonseparable;
        out.total = out.one_electron + out.overlap + out.two_electron;
        return out;
    }

    std::expected<DHEq33NonXCGradient, std::string>
    build_dh_eq33_non_xc_gradient(
        const DHRelaxedDifferenceDensity &relaxed,
        const DHOverlapDensity &overlap,
        const DHEq46_47TwoParticleDensity &two_particle,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const DHEq33NonXCDerivatives &derivatives,
        const DHEq47TiledExecution &eq47_tiled)
    {
        const Eigen::Index nao = mo_coeff.rows();
        const Eigen::Index nmo = mo_coeff.cols();
        const bool separable_factorized = two_particle.ground_density_ao.rows() == nao &&
            two_particle.ground_density_ao.cols() == nao && two_particle.ground_density_ao.allFinite() &&
            two_particle.relaxed_difference_ao.rows() == nao &&
            two_particle.relaxed_difference_ao.cols() == nao && two_particle.relaxed_difference_ao.allFinite() &&
            std::isfinite(two_particle.exact_exchange) && two_particle.exact_exchange >= 0.0;
        if (nao <= 0 || nmo <= 0 || relaxed.symmetric_mo.rows() != nmo ||
            relaxed.symmetric_mo.cols() != nmo || overlap.symmetric_mo.rows() != nmo ||
            overlap.symmetric_mo.cols() != nmo || two_particle.n_ao != nao || !separable_factorized ||
            !eq47_tiled.amplitudes || !eq47_tiled.mo_coeff)
            return std::unexpected("DH Eq. 33 non-XC gradient: incompatible densities, orbitals, or Eq. 47 stream.");

        const Eigen::MatrixXd d_ao = mo_coeff * relaxed.symmetric_mo * mo_coeff.transpose();
        const Eigen::MatrixXd w_ao = mo_coeff * overlap.symmetric_mo * mo_coeff.transpose();
        DHEq33TwoParticleSource source;
        source.n_ao = two_particle.n_ao;
        source.coulomb_d = two_particle.relaxed_difference_ao;
        source.coulomb_p = two_particle.ground_density_ao;
        source.exchange.push_back({two_particle.relaxed_difference_ao, two_particle.ground_density_ao,
            -0.5 * two_particle.exact_exchange});
        source.pair.push_back(make_dh_eq47_pair_channel(*eq47_tiled.amplitudes, *eq47_tiled.mo_coeff));
        source.pair.back().c_s_working = source.pair.back().c_t_working = eq47_tiled.working_mo_coeff;
        source.occupied_tile = eq47_tiled.occupied_tile;
        source.mu_tile = eq47_tiled.mu_tile;
        source.nu_tile = eq47_tiled.nu_tile;
        source.kappa_tile = eq47_tiled.kappa_tile;
        source.tau_tile = eq47_tiled.tau_tile;
        source.workspace = eq47_tiled.workspace;
        return build_dh_eq33_direct_non_xc_gradient(d_ao, w_ao, source, derivatives);
    }

    std::expected<DHEq33XCFixedDensityGradient, std::string>
    build_dh_eq33_xc_fixed_density_gradient(
        const DHRelaxedDifferenceDensity &relaxed,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const DHEq33XCFixedDensityInputs &inputs)
    {
        if (inputs.molecule == nullptr || inputs.basis == nullptr || inputs.molecular_grid == nullptr ||
            inputs.ao_grid == nullptr ||
            inputs.exchange_functional == nullptr || inputs.correlation_functional == nullptr ||
            inputs.exchange_functional->is_lda_like() != inputs.correlation_functional->is_lda_like() ||
            inputs.exchange_functional->is_gga_like() != inputs.correlation_functional->is_gga_like())
            return std::unexpected("DH Eq. 33 XC-II: invalid fixed-density grid or functional inputs.");

        const Eigen::Index nao = mo_coeff.rows();
        const Eigen::Index nmo = mo_coeff.cols();
        const auto &mol = *inputs.molecule;
        const auto &grid = *inputs.molecular_grid;
        const auto &ao = *inputs.ao_grid;
        if (nao == 0 || relaxed.symmetric_mo.rows() != nmo || relaxed.symmetric_mo.cols() != nmo ||
            inputs.ground_density_ao.rows() != nao || inputs.ground_density_ao.cols() != nao ||
            ao.nbasis() != nao || grid.points.rows() != ao.npoints() || grid.points.cols() != 4)
            return std::unexpected("DH Eq. 33 XC-II: inconsistent density or AO grid dimensions.");

        const Eigen::MatrixXd d_ao = mo_coeff * relaxed.symmetric_mo * mo_coeff.transpose();
        auto ground = evaluate_density_on_grid(ao, inputs.ground_density_ao);
        auto difference = evaluate_density_on_grid(ao, d_ao);
        if (!ground || !difference)
            return std::unexpected("DH Eq. 33 XC-II: failed to evaluate ground or relaxed density on grid.");
        auto atoms_bf = atom_bf_lists(mol, *inputs.basis);
        if (!atoms_bf) return std::unexpected(atoms_bf.error());

        const Eigen::Index npts = ao.npoints();
        std::vector<double> rho(static_cast<std::size_t>(npts));
        for (Eigen::Index p = 0; p < npts; ++p)
            rho[static_cast<std::size_t>(p)] = ground->total.rho(p);

        const auto zero_correlation_if_combined = [&inputs](std::vector<double> &values)
        {
            if (inputs.exchange_functional->is_combined_exchange_correlation())
                std::fill(values.begin(), values.end(), 0.0);
        };
        std::vector<double> frr_x, frr_c, frs_x, frs_c, fss_x, fss_c, fs_x, fs_c;
        if (inputs.exchange_functional->is_lda_like())
        {
            auto x = inputs.exchange_functional->evaluate_lda_fxc(rho, static_cast<int>(npts), frr_x);
            auto c = inputs.correlation_functional->evaluate_lda_fxc(rho, static_cast<int>(npts), frr_c);
            if (!x || !c) return std::unexpected("DH Eq. 33 XC-II: LDA fxc evaluation failed.");
            zero_correlation_if_combined(frr_c);
        }
        else if (inputs.exchange_functional->is_gga_like())
        {
            std::vector<double> sigma(static_cast<std::size_t>(npts));
            {
                // Whole-grid sigma is evaluated once; release it before Libxc.
                const Eigen::VectorXd ground_sigma = ground->total.gradient_squared();
                for (Eigen::Index p = 0; p < npts; ++p)
                    sigma[static_cast<std::size_t>(p)] = ground_sigma(p);
            }
            std::vector<double> exc;
            std::vector<double> vrho_x, vrho_c, exc_c;
            auto vx = inputs.exchange_functional->evaluate_gga_exc_vxc(
                rho, sigma, static_cast<int>(npts), exc, vrho_x, fs_x);
            auto vc = inputs.correlation_functional->evaluate_gga_exc_vxc(
                rho, sigma, static_cast<int>(npts), exc_c, vrho_c, fs_c);
            auto fx = inputs.exchange_functional->evaluate_gga_fxc(
                rho, sigma, static_cast<int>(npts), frr_x, frs_x, fss_x);
            auto fc = inputs.correlation_functional->evaluate_gga_fxc(
                rho, sigma, static_cast<int>(npts), frr_c, frs_c, fss_c);
            if (!vx || !vc || !fx || !fc)
                return std::unexpected("DH Eq. 33 XC-II: GGA vxc/fxc evaluation failed.");
            if (inputs.exchange_functional->is_combined_exchange_correlation())
            {
                std::fill(frr_c.begin(), frr_c.end(), 0.0);
                std::fill(frs_c.begin(), frs_c.end(), 0.0);
                std::fill(fss_c.begin(), fss_c.end(), 0.0);
                std::fill(fs_c.begin(), fs_c.end(), 0.0);
            }
        }
        else
            return std::unexpected("DH Eq. 33 XC-II: functional is neither LDA-like nor GGA-like.");

        DHEq33XCFixedDensityGradient out;
        out.gradient = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(mol.natoms), 3);
        const bool gga = inputs.exchange_functional->is_gga_like();

        // Per AO block: P_phi = phi P_sym (and P_grad for GGA) by one GEMM, so
        // each point runs in O(natoms * nao_atom), and the block's own AO
        // Hessian; no array spans the grid.
        const Eigen::MatrixXd P_sym = 0.5 * (inputs.ground_density_ao + inputs.ground_density_ao.transpose());
        auto summed = sum_dense_ao_blocks(
            ao, grid, gga ? inputs.basis : nullptr, static_cast<Eigen::Index>(mol.natoms), 3,
            [&](Eigen::Index p0, const AOGridEvaluation &blk, const AOGridHessian *hess, Eigen::MatrixXd &lg)
                -> std::expected<void, std::string>
            {
                const Eigen::MatrixXd P_phi = blk.values * P_sym;
                Eigen::MatrixXd P_gx, P_gy, P_gz;
                if (gga)
                {
                    P_gx.noalias() = blk.grad_x * P_sym;
                    P_gy.noalias() = blk.grad_y * P_sym;
                    P_gz.noalias() = blk.grad_z * P_sym;
                }
                const Eigen::MatrixXd *ao_g[3] = {&blk.grad_x, &blk.grad_y, &blk.grad_z};
                const Eigen::MatrixXd *P_g[3] = {&P_gx, &P_gy, &P_gz};
                for (Eigen::Index l = 0; l < blk.npoints(); ++l)
                {
                    const Eigen::Index p = p0 + l;
                    const double weight = grid.points(p, 3);
                    if (weight == 0.0) continue;
                    const std::size_t pi = static_cast<std::size_t>(p);
                    const Eigen::Vector3d grad_p{ground->total.grad_x(p), ground->total.grad_y(p), ground->total.grad_z(p)};
                    const Eigen::Vector3d grad_d{difference->total.grad_x(p), difference->total.grad_y(p), difference->total.grad_z(p)};
                    const double frr = frr_x[pi] + frr_c[pi];
                    const double frs = gga ? (frs_x[pi] + frs_c[pi]) : 0.0;
                    const double fss = gga ? (fss_x[pi] + fss_c[pi]) : 0.0;
                    const double fs = gga ? (fs_x[pi] + fs_c[pi]) : 0.0;
                    const double rho_d = difference->total.rho(p);
                    const double dot_pd = gga ? grad_p.dot(grad_d) : 0.0;

                    for (std::size_t atom = 0; atom < mol.natoms; ++atom)
                    {
                        const auto &bfs = (*atoms_bf)[atom];
                        for (int q = 0; q < 3; ++q)
                        {
                            const Eigen::MatrixXd &gq = *ao_g[q];
                            double r = 0.0;
                            for (int mu : bfs)
                                r += gq(l, mu) * P_phi(l, mu);
                            r *= -2.0;
                            if (!gga)
                            {
                                lg(static_cast<Eigen::Index>(atom), q) += weight * frr * r * rho_d;
                                continue;
                            }
                            Eigen::Vector3d g = Eigen::Vector3d::Zero();
                            for (int axis_g = 0; axis_g < 3; ++axis_g)
                            {
                                const Eigen::MatrixXd &hqg = hessian_component(*hess, q, axis_g);
                                const Eigen::MatrixXd &Pg = *P_g[axis_g];
                                double sum = 0.0;
                                for (int mu : bfs)
                                    sum += hqg(l, mu) * P_phi(l, mu) + gq(l, mu) * Pg(l, mu);
                                g(axis_g) = -2.0 * sum;
                            }
                            const double dot_pg = grad_p.dot(g);
                            lg(static_cast<Eigen::Index>(atom), q) += weight * (
                                (frr * r + 2.0 * frs * dot_pg) * rho_d +
                                2.0 * (frs * r + 2.0 * fss * dot_pg) * dot_pd +
                                2.0 * fs * g.dot(grad_d));
                        }
                    }
                }
                return {};
            });
        if (!summed) return std::unexpected("DH Eq. 33 XC-II: " + summed.error());
        out.gradient = std::move(*summed);
        return out;
    }

    std::expected<DHEq33XCLDAMovingGridGradient, std::string>
    build_dh_eq33_xc_lda_moving_grid_gradient(
        const DHRelaxedDifferenceDensity &relaxed,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const DHEq33XCFixedDensityInputs &inputs)
    {
        if (inputs.molecule == nullptr || inputs.molecular_grid == nullptr || inputs.ao_grid == nullptr ||
            inputs.exchange_functional == nullptr || inputs.correlation_functional == nullptr ||
            !inputs.exchange_functional->is_lda_like() || !inputs.correlation_functional->is_lda_like())
            return std::unexpected("DH Eq. 33 LDA moving-grid XC-II: invalid LDA grid or functional inputs.");

        const Eigen::Index nao = mo_coeff.rows();
        const Eigen::Index nmo = mo_coeff.cols();
        const auto &mol = *inputs.molecule;
        const auto &grid = *inputs.molecular_grid;
        const auto &ao = *inputs.ao_grid;
        if (nao == 0 || relaxed.symmetric_mo.rows() != nmo || relaxed.symmetric_mo.cols() != nmo ||
            inputs.ground_density_ao.rows() != nao || inputs.ground_density_ao.cols() != nao ||
            ao.nbasis() != nao || grid.points.rows() != ao.npoints() || grid.points.cols() != 4 ||
            grid.owner.size() != ao.npoints() || grid.atomic_weights.size() != ao.npoints())
            return std::unexpected("DH Eq. 33 LDA moving-grid XC-II: inconsistent density or molecular grid dimensions.");

        const Eigen::MatrixXd d_ao = mo_coeff * relaxed.symmetric_mo * mo_coeff.transpose();
        const auto ground = evaluate_density_on_grid(ao, inputs.ground_density_ao);
        const auto difference = evaluate_density_on_grid(ao, d_ao);
        if (!ground || !difference)
            return std::unexpected("DH Eq. 33 LDA moving-grid XC-II: failed to evaluate density on grid.");

        const Eigen::Index npts = ao.npoints();
        std::vector<double> rho(static_cast<std::size_t>(npts));
        for (Eigen::Index p = 0; p < npts; ++p)
            rho[static_cast<std::size_t>(p)] = ground->total.rho(p);
        std::vector<double> exc_x, exc_c, vrho_x, vrho_c, frr_x, frr_c;
        const auto vx = inputs.exchange_functional->evaluate_lda_exc_vxc(
            rho, static_cast<int>(npts), exc_x, vrho_x);
        const auto vc = inputs.correlation_functional->evaluate_lda_exc_vxc(
            rho, static_cast<int>(npts), exc_c, vrho_c);
        const auto fx = inputs.exchange_functional->evaluate_lda_fxc(
            rho, static_cast<int>(npts), frr_x);
        const auto fc = inputs.correlation_functional->evaluate_lda_fxc(
            rho, static_cast<int>(npts), frr_c);
        if (!vx || !vc || !fx || !fc)
            return std::unexpected("DH Eq. 33 LDA moving-grid XC-II: LDA vxc/fxc evaluation failed.");
        if (inputs.exchange_functional->is_combined_exchange_correlation())
        {
            std::fill(vrho_c.begin(), vrho_c.end(), 0.0);
            std::fill(frr_c.begin(), frr_c.end(), 0.0);
        }

        DHEq33XCLDAMovingGridGradient out;
        out.becke_partition = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(mol.natoms), 3);
        out.point_translation = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(mol.natoms), 3);
        for (Eigen::Index p = 0; p < npts; ++p)
        {
            const double weight = grid.points(p, 3);
            if (weight == 0.0) continue;
            const int owner = grid.owner(p);
            if (owner < 0 || owner >= static_cast<int>(mol.natoms))
                return std::unexpected("DH Eq. 33 LDA moving-grid XC-II: grid owner is out of range.");
            const std::size_t pi = static_cast<std::size_t>(p);
            const double vrho = vrho_x[pi] + vrho_c[pi];
            const double frr = frr_x[pi] + frr_c[pi];
            const double rho_d = difference->total.rho(p);
            const double integrand = vrho * rho_d;
            const auto dpartition = becke_partition_owner_derivatives(grid, mol, p);
            if (!dpartition) return std::unexpected(dpartition.error());
            for (std::size_t atom = 0; atom < mol.natoms; ++atom)
                for (int q = 0; q < 3; ++q)
                    out.becke_partition(static_cast<Eigen::Index>(atom), q) +=
                        grid.atomic_weights(p) * (*dpartition)(static_cast<Eigen::Index>(atom), q) * integrand;
            for (int q = 0; q < 3; ++q)
            {
                const double drho_dq = q == 0 ? difference->total.grad_x(p) :
                    (q == 1 ? difference->total.grad_y(p) : difference->total.grad_z(p));
                const double drho_pq = q == 0 ? ground->total.grad_x(p) :
                    (q == 1 ? ground->total.grad_y(p) : ground->total.grad_z(p));
                out.point_translation(owner, q) += weight *
                    (frr * drho_pq * rho_d + vrho * drho_dq);
            }
        }
        out.total = out.becke_partition + out.point_translation;
        return out;
    }

    std::expected<DHEq33XCLDADifferenceAOGradient, std::string>
    build_dh_eq33_xc_lda_difference_ao_gradient(
        const DHRelaxedDifferenceDensity &relaxed,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const DHEq33XCFixedDensityInputs &inputs)
    {
        if (inputs.molecule == nullptr || inputs.basis == nullptr || inputs.molecular_grid == nullptr ||
            inputs.ao_grid == nullptr || inputs.exchange_functional == nullptr ||
            inputs.correlation_functional == nullptr || !inputs.exchange_functional->is_lda_like() ||
            !inputs.correlation_functional->is_lda_like())
            return std::unexpected("DH Eq. 33 LDA D-AO XC-II: invalid LDA grid or functional inputs.");
        const Eigen::Index nao = mo_coeff.rows();
        const Eigen::Index nmo = mo_coeff.cols();
        const auto &mol = *inputs.molecule;
        const auto &grid = *inputs.molecular_grid;
        const auto &ao = *inputs.ao_grid;
        if (nao == 0 || relaxed.symmetric_mo.rows() != nmo || relaxed.symmetric_mo.cols() != nmo ||
            inputs.ground_density_ao.rows() != nao || inputs.ground_density_ao.cols() != nao ||
            ao.nbasis() != nao || grid.points.rows() != ao.npoints() || grid.points.cols() != 4)
            return std::unexpected("DH Eq. 33 LDA D-AO XC-II: inconsistent density or AO grid dimensions.");
        const Eigen::MatrixXd d_ao = mo_coeff * relaxed.symmetric_mo * mo_coeff.transpose();
        const auto ground = evaluate_density_on_grid(ao, inputs.ground_density_ao);
        if (!ground)
            return std::unexpected("DH Eq. 33 LDA D-AO XC-II: failed to evaluate ground density on grid.");
        const auto atoms_bf = atom_bf_lists(mol, *inputs.basis);
        if (!atoms_bf) return std::unexpected(atoms_bf.error());
        const Eigen::Index npts = ao.npoints();
        std::vector<double> rho(static_cast<std::size_t>(npts)), exc_x, exc_c, vrho_x, vrho_c;
        for (Eigen::Index p = 0; p < npts; ++p)
            rho[static_cast<std::size_t>(p)] = ground->total.rho(p);
        const auto vx = inputs.exchange_functional->evaluate_lda_exc_vxc(
            rho, static_cast<int>(npts), exc_x, vrho_x);
        const auto vc = inputs.correlation_functional->evaluate_lda_exc_vxc(
            rho, static_cast<int>(npts), exc_c, vrho_c);
        if (!vx || !vc)
            return std::unexpected("DH Eq. 33 LDA D-AO XC-II: LDA vxc evaluation failed.");
        if (inputs.exchange_functional->is_combined_exchange_correlation())
            std::fill(vrho_c.begin(), vrho_c.end(), 0.0);
        DHEq33XCLDADifferenceAOGradient out;
        out.gradient = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(mol.natoms), 3);
        const Eigen::MatrixXd D_sym = 0.5 * (d_ao + d_ao.transpose());
        auto summed = sum_dense_ao_blocks(
            ao, grid, nullptr, static_cast<Eigen::Index>(mol.natoms), 3,
            [&](Eigen::Index p0, const AOGridEvaluation &blk, const AOGridHessian *, Eigen::MatrixXd &lg)
                -> std::expected<void, std::string>
            {
                const Eigen::MatrixXd D_phi = blk.values * D_sym;
                const Eigen::MatrixXd *ao_g[3] = {&blk.grad_x, &blk.grad_y, &blk.grad_z};
                for (Eigen::Index l = 0; l < blk.npoints(); ++l)
                {
                    const Eigen::Index p = p0 + l;
                    const double weight = grid.points(p, 3);
                    if (weight == 0.0) continue;
                    const double vrho = vrho_x[static_cast<std::size_t>(p)] + vrho_c[static_cast<std::size_t>(p)];
                    for (std::size_t atom = 0; atom < mol.natoms; ++atom)
                    {
                        const auto &bfs = (*atoms_bf)[atom];
                        for (int q = 0; q < 3; ++q)
                        {
                            const Eigen::MatrixXd &gq = *ao_g[q];
                            double r = 0.0;
                            for (int mu : bfs)
                                r += gq(l, mu) * D_phi(l, mu);
                            lg(static_cast<Eigen::Index>(atom), q) += weight * vrho * (-2.0 * r);
                        }
                    }
                }
                return {};
            });
        if (!summed) return std::unexpected("DH Eq. 33 LDA D-AO XC-II: " + summed.error());
        out.gradient = std::move(*summed);
        return out;
    }

    std::expected<DHEq33XCGGAMovingGridGradient, std::string>
    build_dh_eq33_xc_gga_moving_grid_gradient(
        const DHRelaxedDifferenceDensity &relaxed,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const DHEq33XCFixedDensityInputs &inputs)
    {
        if (inputs.molecule == nullptr || inputs.basis == nullptr || inputs.molecular_grid == nullptr ||
            inputs.ao_grid == nullptr || inputs.exchange_functional == nullptr ||
            inputs.correlation_functional == nullptr || !inputs.exchange_functional->is_gga_like() ||
            !inputs.correlation_functional->is_gga_like())
            return std::unexpected("DH Eq. 33 GGA moving-grid XC-II: invalid GGA grid or functional inputs.");

        const Eigen::Index nao = mo_coeff.rows();
        const Eigen::Index nmo = mo_coeff.cols();
        const auto &mol = *inputs.molecule;
        const auto &grid = *inputs.molecular_grid;
        const auto &ao = *inputs.ao_grid;
        if (nao == 0 || relaxed.symmetric_mo.rows() != nmo || relaxed.symmetric_mo.cols() != nmo ||
            inputs.ground_density_ao.rows() != nao || inputs.ground_density_ao.cols() != nao ||
            ao.nbasis() != nao ||
            grid.points.rows() != ao.npoints() || grid.points.cols() != 4 ||
            grid.owner.size() != ao.npoints() || grid.atomic_weights.size() != ao.npoints())
            return std::unexpected("DH Eq. 33 GGA moving-grid XC-II: inconsistent density or AO grid dimensions.");

        const Eigen::MatrixXd d_ao = mo_coeff * relaxed.symmetric_mo * mo_coeff.transpose();
        const auto ground = evaluate_density_on_grid(ao, inputs.ground_density_ao);
        const auto difference = evaluate_density_on_grid(ao, d_ao);
        if (!ground || !difference)
            return std::unexpected("DH Eq. 33 GGA moving-grid XC-II: failed to evaluate density on grid.");

        const Eigen::Index npts = ao.npoints();
        std::vector<double> rho(static_cast<std::size_t>(npts)), sigma(static_cast<std::size_t>(npts));
        {
            const Eigen::VectorXd ground_sigma = ground->total.gradient_squared();
            for (Eigen::Index p = 0; p < npts; ++p)
            {
                rho[static_cast<std::size_t>(p)] = ground->total.rho(p);
                sigma[static_cast<std::size_t>(p)] = ground_sigma(p);
            }
        }
        std::vector<double> exc_x, exc_c, vrho_x, vrho_c, fs_x, fs_c;
        std::vector<double> frr_x, frr_c, frs_x, frs_c, fss_x, fss_c;
        const auto vx = inputs.exchange_functional->evaluate_gga_exc_vxc(
            rho, sigma, static_cast<int>(npts), exc_x, vrho_x, fs_x);
        const auto vc = inputs.correlation_functional->evaluate_gga_exc_vxc(
            rho, sigma, static_cast<int>(npts), exc_c, vrho_c, fs_c);
        const auto fx = inputs.exchange_functional->evaluate_gga_fxc(
            rho, sigma, static_cast<int>(npts), frr_x, frs_x, fss_x);
        const auto fc = inputs.correlation_functional->evaluate_gga_fxc(
            rho, sigma, static_cast<int>(npts), frr_c, frs_c, fss_c);
        if (!vx || !vc || !fx || !fc)
            return std::unexpected("DH Eq. 33 GGA moving-grid XC-II: GGA vxc/fxc evaluation failed.");
        if (inputs.exchange_functional->is_combined_exchange_correlation())
        {
            std::fill(vrho_c.begin(), vrho_c.end(), 0.0);
            std::fill(fs_c.begin(), fs_c.end(), 0.0);
            std::fill(frr_c.begin(), frr_c.end(), 0.0);
            std::fill(frs_c.begin(), frs_c.end(), 0.0);
            std::fill(fss_c.begin(), fss_c.end(), 0.0);
        }

        const Eigen::MatrixXd p_symmetric = 0.5 * (inputs.ground_density_ao + inputs.ground_density_ao.transpose());
        const Eigen::MatrixXd d_symmetric = 0.5 * (d_ao + d_ao.transpose());
        // Spatial derivative of grad(rho) at a point of one AO block, from that
        // block's AO values, gradients and Hessian (local row l).
        const auto spatial_hessian_column = [](const AOGridEvaluation &blk, const AOGridHessian &hess,
                                               const Eigen::MatrixXd &density, Eigen::Index l, int q) -> Eigen::Vector3d
        {
            const Eigen::VectorXd phi = blk.values.row(l).transpose();
            const std::array<Eigen::VectorXd, 3> grad = {
                blk.grad_x.row(l).transpose(), blk.grad_y.row(l).transpose(), blk.grad_z.row(l).transpose()};
            const Eigen::VectorXd density_phi = density * phi;
            const Eigen::VectorXd density_grad_q = density * grad[static_cast<std::size_t>(q)];
            Eigen::Vector3d out;
            for (int axis = 0; axis < 3; ++axis)
                out(axis) = 2.0 * (hessian_component(hess, axis, q).row(l).dot(density_phi) +
                                   grad[static_cast<std::size_t>(axis)].dot(density_grad_q));
            return out;
        };

        // Columns 0-2 the Becke-partition channel, 3-5 the point translation.
        auto summed = sum_dense_ao_blocks(
            ao, grid, inputs.basis, static_cast<Eigen::Index>(mol.natoms), 6,
            [&](Eigen::Index p0, const AOGridEvaluation &blk, const AOGridHessian *hess, Eigen::MatrixXd &lg)
                -> std::expected<void, std::string>
            {
                for (Eigen::Index l = 0; l < blk.npoints(); ++l)
                {
                    const Eigen::Index p = p0 + l;
                    const double weight = grid.points(p, 3);
                    if (weight == 0.0) continue;
                    const int owner = grid.owner(p);
                    if (owner < 0 || owner >= static_cast<int>(mol.natoms))
                        return std::unexpected("DH Eq. 33 GGA moving-grid XC-II: grid owner is out of range.");
                    const std::size_t pi = static_cast<std::size_t>(p);
                    const Eigen::Vector3d grad_p{ground->total.grad_x(p), ground->total.grad_y(p), ground->total.grad_z(p)};
                    const Eigen::Vector3d grad_d{difference->total.grad_x(p), difference->total.grad_y(p), difference->total.grad_z(p)};
                    const double vrho = vrho_x[pi] + vrho_c[pi];
                    const double fs = fs_x[pi] + fs_c[pi];
                    const double frr = frr_x[pi] + frr_c[pi];
                    const double frs = frs_x[pi] + frs_c[pi];
                    const double fss = fss_x[pi] + fss_c[pi];
                    const double rho_d = difference->total.rho(p);
                    const double dot_pd = grad_p.dot(grad_d);
                    const auto dpartition = becke_partition_owner_derivatives(grid, mol, p);
                    if (!dpartition) return std::unexpected(dpartition.error());
                    const double integrand = vrho * rho_d + 2.0 * fs * dot_pd;
                    for (std::size_t atom = 0; atom < mol.natoms; ++atom)
                        for (int q = 0; q < 3; ++q)
                            lg(static_cast<Eigen::Index>(atom), q) +=
                                grid.atomic_weights(p) * (*dpartition)(static_cast<Eigen::Index>(atom), q) * integrand;
                    for (int q = 0; q < 3; ++q)
                    {
                        const Eigen::Vector3d h_p_q = spatial_hessian_column(blk, *hess, p_symmetric, l, q);
                        const Eigen::Vector3d h_d_q = spatial_hessian_column(blk, *hess, d_symmetric, l, q);
                        const double dp_sigma = 2.0 * grad_p.dot(h_p_q);
                        const double derivative =
                            (frr * grad_p(q) + frs * dp_sigma) * rho_d + vrho * grad_d(q) +
                            2.0 * (frs * grad_p(q) + fss * dp_sigma) * dot_pd +
                            2.0 * fs * (h_p_q.dot(grad_d) + grad_p.dot(h_d_q));
                        lg(owner, 3 + q) += weight * derivative;
                    }
                }
                return {};
            });
        if (!summed) return std::unexpected("DH Eq. 33 GGA moving-grid XC-II: " + summed.error());
        DHEq33XCGGAMovingGridGradient out;
        out.becke_partition = summed->leftCols(3);
        out.point_translation = summed->rightCols(3);
        out.total = out.becke_partition + out.point_translation;
        return out;
    }

    std::expected<DHEq33XCGGADifferenceAOGradient, std::string>
    build_dh_eq33_xc_gga_difference_ao_gradient(
        const DHRelaxedDifferenceDensity &relaxed,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const DHEq33XCFixedDensityInputs &inputs)
    {
        if (inputs.molecule == nullptr || inputs.basis == nullptr || inputs.molecular_grid == nullptr ||
            inputs.ao_grid == nullptr || inputs.exchange_functional == nullptr ||
            inputs.correlation_functional == nullptr || !inputs.exchange_functional->is_gga_like() ||
            !inputs.correlation_functional->is_gga_like())
            return std::unexpected("DH Eq. 33 GGA D-AO XC-II: invalid GGA grid or functional inputs.");
        const Eigen::Index nao = mo_coeff.rows();
        const Eigen::Index nmo = mo_coeff.cols();
        const auto &mol = *inputs.molecule;
        const auto &grid = *inputs.molecular_grid;
        const auto &ao = *inputs.ao_grid;
        if (nao == 0 || relaxed.symmetric_mo.rows() != nmo || relaxed.symmetric_mo.cols() != nmo ||
            inputs.ground_density_ao.rows() != nao || inputs.ground_density_ao.cols() != nao ||
            ao.nbasis() != nao || grid.points.rows() != ao.npoints() || grid.points.cols() != 4)
            return std::unexpected("DH Eq. 33 GGA D-AO XC-II: inconsistent density or AO grid dimensions.");
        const Eigen::MatrixXd d_ao = mo_coeff * relaxed.symmetric_mo * mo_coeff.transpose();
        const auto ground = evaluate_density_on_grid(ao, inputs.ground_density_ao);
        if (!ground)
            return std::unexpected("DH Eq. 33 GGA D-AO XC-II: failed to evaluate ground density on grid.");
        const auto atoms_bf = atom_bf_lists(mol, *inputs.basis);
        if (!atoms_bf) return std::unexpected(atoms_bf.error());
        const Eigen::Index npts = ao.npoints();
        std::vector<double> rho(static_cast<std::size_t>(npts)), sigma(static_cast<std::size_t>(npts));
        {
            const Eigen::VectorXd ground_sigma = ground->total.gradient_squared();
            for (Eigen::Index p = 0; p < npts; ++p)
            {
                rho[static_cast<std::size_t>(p)] = ground->total.rho(p);
                sigma[static_cast<std::size_t>(p)] = ground_sigma(p);
            }
        }
        std::vector<double> exc_x, exc_c, vrho_x, vrho_c, fs_x, fs_c;
        const auto vx = inputs.exchange_functional->evaluate_gga_exc_vxc(
            rho, sigma, static_cast<int>(npts), exc_x, vrho_x, fs_x);
        const auto vc = inputs.correlation_functional->evaluate_gga_exc_vxc(
            rho, sigma, static_cast<int>(npts), exc_c, vrho_c, fs_c);
        if (!vx || !vc)
            return std::unexpected("DH Eq. 33 GGA D-AO XC-II: GGA vxc evaluation failed.");
        if (inputs.exchange_functional->is_combined_exchange_correlation())
        {
            std::fill(vrho_c.begin(), vrho_c.end(), 0.0);
            std::fill(fs_c.begin(), fs_c.end(), 0.0);
        }
        DHEq33XCGGADifferenceAOGradient out;
        out.gradient = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(mol.natoms), 3);
        const Eigen::MatrixXd D_sym = 0.5 * (d_ao + d_ao.transpose());
        auto summed = sum_dense_ao_blocks(
            ao, grid, inputs.basis, static_cast<Eigen::Index>(mol.natoms), 3,
            [&](Eigen::Index p0, const AOGridEvaluation &blk, const AOGridHessian *hess, Eigen::MatrixXd &lg)
                -> std::expected<void, std::string>
            {
                const Eigen::MatrixXd D_phi = blk.values * D_sym;
                const Eigen::MatrixXd D_gx = blk.grad_x * D_sym;
                const Eigen::MatrixXd D_gy = blk.grad_y * D_sym;
                const Eigen::MatrixXd D_gz = blk.grad_z * D_sym;
                const Eigen::MatrixXd *ao_g[3] = {&blk.grad_x, &blk.grad_y, &blk.grad_z};
                const Eigen::MatrixXd *D_g[3] = {&D_gx, &D_gy, &D_gz};
                for (Eigen::Index l = 0; l < blk.npoints(); ++l)
                {
                    const Eigen::Index p = p0 + l;
                    const double weight = grid.points(p, 3);
                    if (weight == 0.0) continue;
                    const std::size_t pi = static_cast<std::size_t>(p);
                    const double vrho = vrho_x[pi] + vrho_c[pi];
                    const double fs = fs_x[pi] + fs_c[pi];
                    const Eigen::Vector3d grad_p{ground->total.grad_x(p), ground->total.grad_y(p), ground->total.grad_z(p)};
                    for (std::size_t atom = 0; atom < mol.natoms; ++atom)
                    {
                        const auto &bfs = (*atoms_bf)[atom];
                        for (int q = 0; q < 3; ++q)
                        {
                            const Eigen::MatrixXd &gq = *ao_g[q];
                            double r = 0.0;
                            for (int mu : bfs)
                                r += gq(l, mu) * D_phi(l, mu);
                            Eigen::Vector3d dgrad = Eigen::Vector3d::Zero();
                            for (int axis_g = 0; axis_g < 3; ++axis_g)
                            {
                                const Eigen::MatrixXd &hqg = hessian_component(*hess, q, axis_g);
                                const Eigen::MatrixXd &Dg = *D_g[axis_g];
                                double sum = 0.0;
                                for (int mu : bfs)
                                    sum += hqg(l, mu) * D_phi(l, mu) + gq(l, mu) * Dg(l, mu);
                                dgrad(axis_g) = -2.0 * sum;
                            }
                            lg(static_cast<Eigen::Index>(atom), q) += weight * (
                                vrho * (-2.0 * r) + 2.0 * fs * grad_p.dot(dgrad));
                        }
                    }
                }
                return {};
            });
        if (!summed) return std::unexpected("DH Eq. 33 GGA D-AO XC-II: " + summed.error());
        out.gradient = std::move(*summed);
        return out;
    }

    std::expected<DHEq33CompleteXCIIGradient, std::string>
    build_dh_eq33_complete_xc_ii_gradient(
        const DHRelaxedDifferenceDensity &relaxed,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const DHEq33XCFixedDensityInputs &inputs)
    {
        if (inputs.exchange_functional == nullptr || inputs.correlation_functional == nullptr ||
            inputs.exchange_functional->is_lda_like() != inputs.correlation_functional->is_lda_like() ||
            inputs.exchange_functional->is_gga_like() != inputs.correlation_functional->is_gga_like())
            return std::unexpected("DH Eq. 33 complete XC-II: incompatible exchange/correlation functionals.");

        const auto p_side = build_dh_eq33_xc_fixed_density_gradient(relaxed, mo_coeff, inputs);
        if (!p_side) return std::unexpected(p_side.error());
        DHEq33CompleteXCIIGradient out;
        out.p_side_fixed = p_side->gradient;
        if (inputs.exchange_functional->is_lda_like())
        {
            const auto d_side = build_dh_eq33_xc_lda_difference_ao_gradient(relaxed, mo_coeff, inputs);
            const auto moving = build_dh_eq33_xc_lda_moving_grid_gradient(relaxed, mo_coeff, inputs);
            if (!d_side) return std::unexpected(d_side.error());
            if (!moving) return std::unexpected(moving.error());
            out.d_side_ao = d_side->gradient;
            out.becke_partition = moving->becke_partition;
            out.point_translation = moving->point_translation;
        }
        else if (inputs.exchange_functional->is_gga_like())
        {
            const auto d_side = build_dh_eq33_xc_gga_difference_ao_gradient(relaxed, mo_coeff, inputs);
            const auto moving = build_dh_eq33_xc_gga_moving_grid_gradient(relaxed, mo_coeff, inputs);
            if (!d_side) return std::unexpected(d_side.error());
            if (!moving) return std::unexpected(moving.error());
            out.d_side_ao = d_side->gradient;
            out.becke_partition = moving->becke_partition;
            out.point_translation = moving->point_translation;
        }
        else
            return std::unexpected("DH Eq. 33 complete XC-II: functional is neither LDA-like nor GGA-like.");
        if (out.p_side_fixed.rows() != out.d_side_ao.rows() ||
            out.p_side_fixed.cols() != out.d_side_ao.cols() ||
            out.p_side_fixed.rows() != out.becke_partition.rows() ||
            out.p_side_fixed.cols() != out.becke_partition.cols() ||
            out.p_side_fixed.rows() != out.point_translation.rows() ||
            out.p_side_fixed.cols() != out.point_translation.cols())
            return std::unexpected("DH Eq. 33 complete XC-II: component dimensions do not agree.");
        out.total = out.p_side_fixed + out.d_side_ao + out.becke_partition + out.point_translation;
        return out;
    }

    bool dh_pt2_has_frozen(const HartreeFock::Correlation::RMP2Result &pt2)
    {
        return !pt2.active_mo.empty() &&
            pt2.active_mo.size() < static_cast<std::size_t>(pt2.n_occ + pt2.n_virt);
    }

    std::expected<HartreeFock::Correlation::RMP2Result, std::string>
    embed_dh_pt2_in_full_frame(const HartreeFock::Correlation::RMP2Result &active,
        const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff, const Eigen::Ref<const Eigen::VectorXd> &mo_energy,
        int n_occ)
    {
        const int nmo = static_cast<int>(mo_coeff.cols());
        if (!active.t2.empty() || !active.t2_pair_packed.empty() || !active.t2_source)
            return std::unexpected("DH frozen-core frame: the PT2 amplitudes must come from the tile source.");
        if (n_occ <= 0 || n_occ >= nmo || mo_energy.size() != nmo ||
            active.active_mo.size() != static_cast<std::size_t>(active.n_occ + active.n_virt))
            return std::unexpected("DH frozen-core frame: inconsistent orbital or active-space dimensions.");
        std::vector<int> occ, vir;
        for (const int p : active.active_mo)
        {
            if (p < 0 || p >= nmo)
                return std::unexpected("DH frozen-core frame: active orbital outside the KS frame.");
            (p < n_occ ? occ : vir).push_back(p < n_occ ? p : p - n_occ);
        }
        if (static_cast<int>(occ.size()) != active.n_occ || static_cast<int>(vir.size()) != active.n_virt)
            return std::unexpected("DH frozen-core frame: active occupied/virtual counts do not match.");
        auto source = HartreeFock::Correlation::make_rmp2_embedded_t2_source(
            active.t2_source, n_occ, nmo - n_occ, std::move(occ), std::move(vir));
        if (!source) return std::unexpected(source.error());
        HartreeFock::Correlation::RMP2Result out = active;
        out.n_occ = n_occ;
        out.n_virt = nmo - n_occ;
        out.mo_coeff = mo_coeff;
        out.mo_energy = mo_energy;
        out.mo_occ = Eigen::VectorXd::Zero(nmo);
        out.mo_occ.head(n_occ).setConstant(2.0);
        out.t2_source = std::move(*source);
        return out;
    }

    std::expected<DHStationaryProducts, std::string>
    build_dh_stationary_products(const HartreeFock::Correlation::RMP2Result &pt2,
        double c_pt2, const Eigen::Ref<const Eigen::MatrixXd> &mo_coeff,
        const DHEq41ResponseOperator &response, const DHMolecularERIBlocks &eq40_blocks,
        DHTildeAmplitudeStorage storage)
    {
        DHStationaryProducts out;
        out.source_pt2 = &pt2;
        out.c_pt2 = c_pt2; out.exact_exchange = response.exact_exchange;
        out.source_mo_coeff = mo_coeff;
        auto amplitudes = build_dh_pt2_amplitude_density(pt2, c_pt2, storage);
        if (!amplitudes) return std::unexpected(amplitudes.error());
        out.amplitudes = std::move(*amplitudes);
        // Eq. 40 reads only the amplitudes and ERIs, so it comes first: with
        // frozen orbitals its G gives the frozen-active blocks of D', which
        // the Eq. 41 response must see.
        auto eq40 = build_dh_eq40_amplitude_rhs(pt2, out.amplitudes, eq40_blocks, c_pt2);
        if (!eq40) return std::unexpected(eq40.error());
        out.eq40_amplitude_rhs = std::move(*eq40);
        if (dh_pt2_has_frozen(pt2))
        {
            // A frozen-core energy is not invariant to frozen-active rotations.
            // The pair term already counts G_fi in the gauge U_fi = -S_fi/2;
            // the canonical condition F_fi = 0 turns the rest into a D-type
            // block contracted with dF_fi/dx in that gauge, so
            // D_fi = D_if = -G_fi / (2 (e_f - e_i)), f frozen, i active, both
            // occupied or both virtual (docs/DH_GRADIENT_EXTENSIONS_SCOPE.md,
            // "The gauge, settled"). G_if = 0: column f carries no amplitude.
            const int no = pt2.n_occ, nmo = pt2.n_occ + pt2.n_virt;
            std::vector<bool> active(static_cast<std::size_t>(nmo), false);
            for (const int p : pt2.active_mo) active[static_cast<std::size_t>(p)] = true;
            const Eigen::MatrixXd &g = out.eq40_amplitude_rhs.pair_coefficients.total;
            const Eigen::VectorXd &e = pt2.mo_energy;
            Eigen::MatrixXd &d = out.amplitudes.dprime_mo;
            for (int f = 0; f < nmo; ++f)
            {
                if (active[static_cast<std::size_t>(f)]) continue;
                const int lo = f < no ? 0 : no, hi = f < no ? no : nmo;
                for (int i = lo; i < hi; ++i)
                    if (active[static_cast<std::size_t>(i)])
                        d(f, i) = d(i, f) = -g(f, i) / (2.0 * (e(f) - e(i)));
            }
            out.amplitudes.dprime_oo = d.topLeftCorner(no, no);
            out.amplitudes.dprime_vv = d.bottomRightCorner(nmo - no, nmo - no);
        }
        auto eq41 = build_dh_eq41_response_density(out.amplitudes, mo_coeff, response);
        if (!eq41) return std::unexpected(eq41.error());
        out.eq41_response = std::move(*eq41);
        auto rhs = build_dh_lagrangian_rhs(out.eq41_response, mo_coeff.leftCols(pt2.n_occ),
            mo_coeff.rightCols(pt2.n_virt), out.eq40_amplitude_rhs, DHRHSConvention::LiteralEq47);
        if (!rhs) return std::unexpected(rhs.error());
        out.lagrangian_rhs = std::move(*rhs);
        return out;
    }

    static std::expected<DHGradientDriverContract, std::string>
    assemble_dh_gradient_driver_contract(const DHGradientDriverInputs &inputs,
        DHStationaryProducts &&stationary)
    {
        if (inputs.pt2_result == nullptr || !inputs.workspace || !std::isfinite(inputs.c_pt2))
            return std::unexpected("DH gradient driver contract: missing PT2 result or invalid PT2 coefficient.");
        const auto &pt2 = *inputs.pt2_result;
        const int nocc = pt2.n_occ;
        const int nvirt = pt2.n_virt;
        const Eigen::Index nmo = static_cast<Eigen::Index>(nocc + nvirt);
        if (nocc <= 0 || nvirt <= 0 || inputs.mo_coeff.cols() != nmo ||
            inputs.mo_coeff.rows() == 0 || inputs.orbital_energies.size() != nmo ||
            inputs.z_ai.rows() != nvirt || inputs.z_ai.cols() != nocc)
            return std::unexpected("DH gradient driver contract: inconsistent PT2, MO, or Z-vector dimensions.");
        if (inputs.xc_inputs.ground_density_ao.rows() != inputs.mo_coeff.rows() ||
            inputs.xc_inputs.ground_density_ao.cols() != inputs.mo_coeff.rows())
            return std::unexpected("DH gradient driver contract: ground AO density does not match MO coefficients.");

        DHGradientDriverContract out;
        const auto valid = [](const Eigen::MatrixXd &m, Eigen::Index rows, Eigen::Index cols)
        { return m.rows()==rows && m.cols()==cols && m.allFinite(); };
        if (stationary.source_pt2 != inputs.pt2_result ||
            stationary.c_pt2 != inputs.c_pt2 || stationary.exact_exchange != inputs.response_operator.exact_exchange ||
            !valid(stationary.source_mo_coeff,inputs.mo_coeff.rows(),nmo) ||
            !stationary.source_mo_coeff.isApprox(inputs.mo_coeff,0.0) ||
            stationary.amplitudes.n_occ!=nocc || stationary.amplitudes.n_virt!=nvirt ||
            !stationary.amplitudes.has_tilde_storage() ||
            !valid(stationary.amplitudes.dprime_oo,nocc,nocc) ||
            !valid(stationary.amplitudes.dprime_vv,nvirt,nvirt) ||
            !valid(stationary.amplitudes.dprime_mo,nmo,nmo) ||
            !valid(stationary.eq41_response.dprime_ao,inputs.mo_coeff.rows(),inputs.mo_coeff.rows()) ||
            !valid(stationary.eq41_response.response_ao,inputs.mo_coeff.rows(),inputs.mo_coeff.rows()) ||
            !valid(stationary.eq40_amplitude_rhs.three_external,nvirt,nocc) ||
            !valid(stationary.eq40_amplitude_rhs.total,nvirt,nocc) ||
            !valid(stationary.eq40_amplitude_rhs.pair_coefficients.total,nmo,nmo) ||
            !valid(stationary.lagrangian_rhs.response_ai,nvirt,nocc) ||
            !valid(stationary.lagrangian_rhs.amplitude_ai,nvirt,nocc) ||
            !valid(stationary.lagrangian_rhs.total_ai,nvirt,nocc) ||
            !valid(stationary.lagrangian_rhs.included_internal_ai,nvirt,nocc) ||
            stationary.lagrangian_rhs.included_internal_ai.norm()!=0.0 ||
            !inputs.mo_coeff.allFinite() || !inputs.orbital_energies.allFinite() || !inputs.z_ai.allFinite())
            return std::unexpected("DH gradient driver contract: stale or invalid stationary products.");
        if (!(stationary.lagrangian_rhs.total_ai-stationary.lagrangian_rhs.response_ai-
              stationary.lagrangian_rhs.amplitude_ai).isZero(1e-12) ||
            !(stationary.lagrangian_rhs.amplitude_ai-stationary.eq40_amplitude_rhs.three_external).isZero(1e-12) ||
            !(stationary.eq40_amplitude_rhs.three_external-
              stationary.eq40_amplitude_rhs.pair_coefficients.total.bottomLeftCorner(nvirt,nocc)+
              stationary.eq40_amplitude_rhs.pair_coefficients.total.topRightCorner(nocc,nvirt).transpose()).isZero(1e-12))
            return std::unexpected("DH gradient driver contract: stationary RHS convention mismatch.");
        static_cast<DHStationaryProducts &>(out) = std::move(stationary);
        auto relaxed = build_dh_relaxed_difference_density(out.amplitudes, inputs.z_ai);
        if (!relaxed) return std::unexpected(relaxed.error());
        out.relaxed_density = std::move(*relaxed);
        // The literal Eq. 47 pair-metric replacement below owns the
        // production amplitude pieces of Eqs. 42--45. Passing no MO ERI
        // data proves these builders cannot retain the old legacy-pair
        // dependency.
        const std::vector<double> no_legacy_pair_eri;
        auto diagonal = build_dh_eq42_43_energy_weighted_density(
            out.relaxed_density, pt2, out.amplitudes, inputs.mo_coeff,
            inputs.orbital_energies, no_legacy_pair_eri, inputs.response_operator, false);
        if (!diagonal) return std::unexpected(diagonal.error());
        out.eq42_43_overlap = std::move(*diagonal);
        auto off_diagonal = build_dh_eq44_45_energy_weighted_density(
            out.relaxed_density, pt2, out.amplitudes, inputs.orbital_energies, no_legacy_pair_eri, false);
        if (!off_diagonal) return std::unexpected(off_diagonal.error());
        out.eq44_45_overlap = std::move(*off_diagonal);
        // Always use the independently validated four-coefficient pair
        // metric derivative, for production as well as contract callers.
        {
            const auto literal_pair = build_dh_eq47_pair_metric_overlap_density(
                out.eq40_amplitude_rhs.pair_coefficients, nocc, nvirt);
            if (!literal_pair) return std::unexpected(literal_pair.error());

            // Preserve the independently derived Eq. (42) response and
            // orbital-energy pieces, then replace only the pair-amplitude
            // pieces.  `w_ai` belongs to Eq. (45), not to the Eq. (47) pair
            // metric derivative, and consequently remains untouched.
            out.eq42_43_overlap.amplitude_oo = literal_pair->w_oo;
            out.eq42_43_overlap.amplitude_vv = literal_pair->w_vv;
            out.eq42_43_overlap.w_oo = out.eq42_43_overlap.response_oo +
                out.eq42_43_overlap.orbital_oo + out.eq42_43_overlap.amplitude_oo;
            out.eq42_43_overlap.w_vv = out.eq42_43_overlap.orbital_vv +
                out.eq42_43_overlap.amplitude_vv;
            out.eq44_45_overlap.w_ia = literal_pair->w_ia;
        }
        auto overlap = build_dh_overlap_density_adapter(out.eq42_43_overlap, out.eq44_45_overlap);
        if (!overlap) return std::unexpected(overlap.error());
        out.overlap_density = std::move(*overlap);
        auto pair_density = build_dh_eq46_47_two_particle_density(
            out.relaxed_density, out.amplitudes, inputs.mo_coeff, inputs.xc_inputs.ground_density_ao,
            inputs.response_operator.exact_exchange);
        if (!pair_density) return std::unexpected(pair_density.error());
        out.two_particle_density = std::move(*pair_density);
        // This context is deliberately stack-bound to the synchronous Eq. 33
        // call. `out` owns the amplitudes; `inputs` owns the MO coefficients.
        // Nothing returned in DHGradientDriverContract may retain either
        // address through this O7.4.3 execution handoff.
        DHEq47BlockWorkspace eq47_workspace;
        const DHEq47TiledExecution eq47_tiled{
            &out.amplitudes, &inputs.mo_coeff, 32, 16, 16, 16, 16,
            &eq47_workspace, inputs.working_mo_coeff.size() ? &inputs.working_mo_coeff : nullptr};
        auto non_xc = build_dh_eq33_non_xc_gradient(
            out.relaxed_density, out.overlap_density, out.two_particle_density,
            inputs.mo_coeff, inputs.workspace->non_xc_derivatives, eq47_tiled);
        if (!non_xc) return std::unexpected(non_xc.error());
        out.non_xc_gradient = std::move(*non_xc);
        out.amplitude_ownership=audit_dh_amplitude_ownership(pt2,out.amplitudes);
        out.eq47_workspace=eq47_workspace;
        out.reference_mo_eri_bytes=inputs.workspace->mo_eri.size()*sizeof(double);
        auto xc_ii = build_dh_eq33_complete_xc_ii_gradient(
            out.relaxed_density, inputs.mo_coeff, inputs.xc_inputs);
        if (!xc_ii) return std::unexpected(xc_ii.error());
        out.xc_ii_gradient = std::move(*xc_ii);
        return out;
    }

    std::expected<DHGradientDriverContract, std::string>
    build_dh_gradient_driver_contract(const DHGradientDriverInputs &inputs, DHStationaryProducts &&stationary)
    {
        if (!inputs.workspace || !inputs.workspace->non_xc_derivatives.direct_one_electron_overlap ||
            !inputs.workspace->non_xc_derivatives.direct_two_electron)
            return std::unexpected("DH gradient driver contract: the derivative workspace has no direct h/S and ERI callbacks.");
        return assemble_dh_gradient_driver_contract(inputs,std::move(stationary));
    }

    std::expected<DHEq33PT2CorrectionGradient, std::string>
    build_dh_eq33_pt2_correction_gradient(const DHGradientDriverContract &contract)
    {
        const Eigen::MatrixXd &xc = contract.xc_ii_gradient.total;
        const Eigen::VectorXd &non_xc = contract.non_xc_gradient.total;
        if (xc.cols() != 3 || xc.rows() == 0 || non_xc.size() != 3 * xc.rows())
            return std::unexpected("DH Eq. 33 correction: non-XC coordinate vector and XC-II atom rows do not agree.");
        DHEq33PT2CorrectionGradient out;
        out.non_xc = Eigen::MatrixXd::Zero(xc.rows(), 3);
        for (Eigen::Index atom = 0; atom < xc.rows(); ++atom)
            for (int q = 0; q < 3; ++q)
                out.non_xc(atom, q) = non_xc(3 * atom + q);
        out.xc_ii = xc;
        out.total = out.non_xc + out.xc_ii;
        return out;
    }
}
