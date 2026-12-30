#include "mp2.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>

#include <unistd.h>

namespace HartreeFock::Correlation
{
    namespace
    {
        std::size_t rmp2_t2_index(int i,int j,int a,int b,int no,int nv)
        { return ((static_cast<std::size_t>(i)*no+j)*nv+a)*nv+b; }

        std::size_t rmp2_pair_index(int p,int q,int npair)
        {
            if (p>q) std::swap(p,q);
            return static_cast<std::size_t>(p)*npair-
                static_cast<std::size_t>(p)*(p-1)/2+(q-p);
        }

        class ScratchT2Source final : public RMP2T2TileSource
        {
        public:
            ScratchT2Source(int no,int nv,std::filesystem::path path)
                : no_(no), nv_(nv), path_(std::move(path)), stream_(path_,std::ios::binary) {}
            ~ScratchT2Source() override
            { stream_.close(); std::error_code ignored; std::filesystem::remove(path_,ignored); }
            int n_occ() const override { return no_; }
            int n_virt() const override { return nv_; }
            std::size_t resident_bytes() const override { return 0; }
            std::expected<RMP2T2PairTile,std::string> read(int p0,int q0,int rows,int cols) const override
            {
                const int npair=no_*nv_;
                if(p0<0 || q0<0 || rows<=0 || cols<=0 || p0+rows>npair || q0+cols>npair)
                    return std::unexpected("RMP2 scratch T2 source: invalid tile extent.");
                RMP2T2PairTile out{nv_,p0,q0,rows,cols,
                    std::vector<double>(static_cast<std::size_t>(rows)*cols)};
                // The file is the packed upper triangle, row-major: row u holds
                // (u,v) for v >= u contiguously. Element (p,q) of the tile is
                // stored at (min,max), so the tile is one contiguous run per
                // tile row (its q >= p part) and one per tile column (its q < p
                // part, read transposed).
                std::vector<double> run;
                const auto read_run=[&](int u,int v0,int v1) -> bool
                {
                    run.resize(static_cast<std::size_t>(v1-v0));
                    stream_.seekg(static_cast<std::streamoff>(rmp2_pair_index(u,v0,npair)*sizeof(double)));
                    stream_.read(reinterpret_cast<char *>(run.data()),
                        static_cast<std::streamsize>(run.size()*sizeof(double)));
                    return static_cast<bool>(stream_);
                };
                const std::lock_guard<std::mutex> lock(mutex_);
                if(!stream_) return std::unexpected("RMP2 scratch T2 source: cannot read amplitude file.");
                for(int ip=0;ip<rows;++ip)
                {
                    const int p=p0+ip, v0=std::max(p,q0), v1=q0+cols;
                    if(v0>=v1) continue;
                    if(!read_run(p,v0,v1)) return std::unexpected("RMP2 scratch T2 source: truncated amplitude file.");
                    std::copy(run.begin(),run.end(),out.values.begin()+static_cast<std::ptrdiff_t>(ip)*cols+(v0-q0));
                }
                for(int iq=0;iq<cols;++iq)
                {
                    const int q=q0+iq, v0=std::max(q+1,p0), v1=p0+rows;
                    if(v0>=v1) continue;
                    if(!read_run(q,v0,v1)) return std::unexpected("RMP2 scratch T2 source: truncated amplitude file.");
                    for(int v=v0;v<v1;++v)
                        out.values[static_cast<std::size_t>(v-p0)*cols+iq]=run[static_cast<std::size_t>(v-v0)];
                }
                return out;
            }
        private:
            int no_,nv_; std::filesystem::path path_;
            mutable std::ifstream stream_;
            mutable std::mutex mutex_;
        };
    }

    namespace
    {
        class EmbeddedT2Source final : public RMP2T2TileSource
        {
        public:
            EmbeddedT2Source(std::shared_ptr<const RMP2T2TileSource> active,int no,int nv,
                             std::vector<int> occ,std::vector<int> vir)
                : active_(std::move(active)), no_(no), nv_(nv), nva_(static_cast<int>(vir.size())),
                  occ_map_(static_cast<std::size_t>(no),-1), vir_map_(static_cast<std::size_t>(nv),-1)
            {
                for(std::size_t k=0;k<occ.size();++k) occ_map_[static_cast<std::size_t>(occ[k])]=static_cast<int>(k);
                for(std::size_t k=0;k<vir.size();++k) vir_map_[static_cast<std::size_t>(vir[k])]=static_cast<int>(k);
            }
            int n_occ() const override { return no_; }
            int n_virt() const override { return nv_; }
            std::size_t resident_bytes() const override { return active_->resident_bytes(); }
            std::expected<RMP2T2PairTile,std::string> read(int p0,int q0,int rows,int cols) const override
            {
                const int npair=no_*nv_;
                if(p0<0 || q0<0 || rows<=0 || cols<=0 || p0+rows>npair || q0+cols>npair)
                    return std::unexpected("RMP2 embedded T2 source: invalid tile extent.");
                // The frame-to-active map is increasing, so the active pairs of a
                // frame range form one contiguous active range: one inner read.
                const auto active_pair=[&](int p)
                {
                    const int i=occ_map_[static_cast<std::size_t>(p/nv_)],a=vir_map_[static_cast<std::size_t>(p%nv_)];
                    return i<0 || a<0 ? -1 : i*nva_+a;
                };
                std::vector<int> pr(static_cast<std::size_t>(rows)),qc(static_cast<std::size_t>(cols));
                int pmin=-1,pmax=-1,qmin=-1,qmax=-1;
                for(int k=0;k<rows;++k) if((pr[static_cast<std::size_t>(k)]=active_pair(p0+k))>=0)
                { if(pmin<0) pmin=pr[static_cast<std::size_t>(k)]; pmax=pr[static_cast<std::size_t>(k)]; }
                for(int k=0;k<cols;++k) if((qc[static_cast<std::size_t>(k)]=active_pair(q0+k))>=0)
                { if(qmin<0) qmin=qc[static_cast<std::size_t>(k)]; qmax=qc[static_cast<std::size_t>(k)]; }
                RMP2T2PairTile out{nv_,p0,q0,rows,cols,std::vector<double>(static_cast<std::size_t>(rows)*cols,0.0)};
                if(pmin<0 || qmin<0) return out;
                auto in=active_->read(pmin,qmin,pmax-pmin+1,qmax-qmin+1);
                if(!in) return std::unexpected(in.error());
                for(int ip=0;ip<rows;++ip) for(int iq=0;iq<cols;++iq)
                {
                    const int p=pr[static_cast<std::size_t>(ip)],q=qc[static_cast<std::size_t>(iq)];
                    if(p>=0 && q>=0)
                        out.values[static_cast<std::size_t>(ip)*cols+iq]=
                            in->values[static_cast<std::size_t>(p-pmin)*in->cols+(q-qmin)];
                }
                return out;
            }
        private:
            std::shared_ptr<const RMP2T2TileSource> active_;
            int no_,nv_,nva_;
            std::vector<int> occ_map_,vir_map_;
        };
    }

    std::expected<std::shared_ptr<const RMP2T2TileSource>,std::string>
    make_rmp2_embedded_t2_source(std::shared_ptr<const RMP2T2TileSource> active,int no,int nv,
                                 std::vector<int> occ,std::vector<int> vir)
    {
        const auto increasing_within=[](const std::vector<int> &v,int n)
        {
            for(std::size_t k=0;k<v.size();++k)
                if(v[k]<0 || v[k]>=n || (k && v[k]<=v[k-1])) return false;
            return true;
        };
        if(!active || no<=0 || nv<=0 || active->n_occ()!=static_cast<int>(occ.size()) ||
            active->n_virt()!=static_cast<int>(vir.size()) || !increasing_within(occ,no) || !increasing_within(vir,nv))
            return std::unexpected("RMP2 embedded T2 source: active amplitudes do not fit the frame.");
        return std::shared_ptr<const RMP2T2TileSource>(
            std::make_shared<EmbeddedT2Source>(std::move(active),no,nv,std::move(occ),std::move(vir)));
    }

    double RMP2PairPackedT2::at(int i,int j,int a,int b) const
    {
        const int npair=n_occ*n_virt;
        if (i<0 || j<0 || a<0 || b<0 || i>=n_occ || j>=n_occ || a>=n_virt || b>=n_virt ||
            values.size()!=static_cast<std::size_t>(npair)*(npair+1)/2)
            return std::numeric_limits<double>::quiet_NaN();
        return values[rmp2_pair_index(i*n_virt+a,j*n_virt+b,npair)];
    }

    std::expected<RMP2PairPackedT2, std::string>
    pack_rmp2_pair_t2(const RMP2Result &result)
    {
        const int no=result.n_occ, nv=result.n_virt;
        const std::size_t nt=static_cast<std::size_t>(no)*no*nv*nv;
        if (no<=0 || nv<=0 || result.t2.size()!=nt)
            return std::unexpected("RMP2 packed T2: invalid canonical amplitude dimensions.");
        const int npair=no*nv;
        RMP2PairPackedT2 out{no,nv,std::vector<double>(static_cast<std::size_t>(npair)*(npair+1)/2)};
        for (int i=0;i<no;++i) for (int j=0;j<no;++j)
            for (int a=0;a<nv;++a) for (int b=0;b<nv;++b)
            {
                const double value=result.t2[rmp2_t2_index(i,j,a,b,no,nv)];
                const double partner=result.t2[rmp2_t2_index(j,i,b,a,no,nv)];
                if (!std::isfinite(value) || std::abs(value-partner)>1e-12)
                    return std::unexpected("RMP2 packed T2: pair-interchange symmetry is violated.");
                out.values[rmp2_pair_index(i*nv+a,j*nv+b,npair)]=value;
            }
        return out;
    }

    std::expected<std::shared_ptr<const RMP2T2TileSource>,std::string>
    make_rmp2_scratch_t2_source(int no,int nv,const std::vector<double> &values)
    {
        const int npair=no*nv;
        if(no<=0 || nv<=0 || values.size()!=static_cast<std::size_t>(npair)*(npair+1)/2)
            return std::unexpected("RMP2 scratch T2 source: invalid packed amplitude extent.");
        // The process id keeps MPI ranks on one node apart.
        static std::atomic<unsigned long long> serial{0};
        const auto stamp=std::chrono::steady_clock::now().time_since_epoch().count();
        const auto path=std::filesystem::temp_directory_path()/
            ("planck-rmp2-t2-"+std::to_string(::getpid())+"-"+std::to_string(stamp)+"-"+std::to_string(serial++)+".bin");
        std::ofstream stream(path,std::ios::binary|std::ios::trunc);
        if(!stream) return std::unexpected("RMP2 scratch T2 source: cannot create amplitude file.");
        stream.write(reinterpret_cast<const char *>(values.data()),static_cast<std::streamsize>(values.size()*sizeof(double)));
        stream.close(); // flushed before the source opens its reader
        if(!stream) { std::error_code ignored; std::filesystem::remove(path,ignored);
            return std::unexpected("RMP2 scratch T2 source: cannot write amplitude file."); }
        return std::shared_ptr<const RMP2T2TileSource>(
            std::make_shared<ScratchT2Source>(no,nv,path));
    }

    double RMP2T2PairTile::at(int i,int j,int a,int b) const
    {
        if (n_virt<=0 || i<0 || j<0 || a<0 || b<0)
            return std::numeric_limits<double>::quiet_NaN();
        const int p=i*n_virt+a, q=j*n_virt+b;
        if (p<p0 || p>=p0+rows || q<q0 || q>=q0+cols ||
            values.size()!=static_cast<std::size_t>(rows)*cols)
            return std::numeric_limits<double>::quiet_NaN();
        return values[static_cast<std::size_t>(p-p0)*cols+(q-q0)];
    }

    std::expected<void, std::string>
    for_each_rmp2_t2_pair_tile(const RMP2Result &result, int pair_tile_width,
                               const RMP2T2PairTileConsumer &consumer)
    {
        if (!result.has_t2() || result.n_occ<=0 || result.n_virt<=0)
            return std::unexpected("RMP2 T2 tile stream: canonical T2 amplitudes are unavailable.");
        if (pair_tile_width<=0)
            return std::unexpected("RMP2 T2 tile stream: pair tile width must be positive.");
        if (!consumer)
            return std::unexpected("RMP2 T2 tile stream: consumer is empty.");
        const int npair=result.n_occ*result.n_virt;
        for (int p0=0;p0<npair;p0+=pair_tile_width)
            for (int q0=0;q0<npair;q0+=pair_tile_width)
            {
                const int rows=std::min(pair_tile_width,npair-p0);
                const int cols=std::min(pair_tile_width,npair-q0);
                auto tile=read_rmp2_t2_pair_tile(result,p0,q0,rows,cols);
                if (!tile) return std::unexpected(tile.error());
                if (!consumer(*tile)) return {};
            }
        return {};
    }

}
