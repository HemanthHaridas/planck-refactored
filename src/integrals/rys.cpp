#include "rys.h"
#include "base/mpi_env.h"
#include "hgp.h"       // Auto path picks between OS, HGP and Rys per quartet.
#include "os.h"        // Auto path OS branch (high-L corner).
#include "rys_roots.h"
#include "rys_detail.h"
#include "screening.h" // Shared HGP-based Schwarz table for the Auto path.
#include "quartet_layout.h"
#include "fused_fock.h"
#include "auto_block_eri.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <tuple>

// ─── Scratch buffer dimensions ────────────────────────────────────────────────
//
// VRR_DIM = 2*MAX_L+1 = 13  (per-axis, matches os.cpp convention)
// The compact 1D VRR tables (Ix/Iy/Iz, [VRR_DIM]^2) and the 3D CD-HRR slice
// (V0_CD/W, [VRR_DIM]^3) are small stack arrays kept at the fixed bound. The
// large 6D accumulator is sized per quartet in RysScratch below (was a fixed
// [VRR_DIM]^6 = 38.5 MB/thread).

using namespace HartreeFock::RysQuad::detail; // VRR_DIM, ScreenedKernelData, _rys_eri_prep, _rys_vrr_1d

// Accumulated Rys 6D intermediate: sum_{roots} w_r * Ix[ax][cx] * Iy[ay][cy] * Iz[az][cz].
//
// The 6D accumulator is the only large Rys scratch buffer. A fixed
// [VRR_DIM]^6 = [13]^6 array would be 38.5 MB/thread (sized off the global
// MAX_L=6), almost all of it unused: under Auto only L_AB+L_CD<=1 quartets
// reach Rys, and even explicit `engine rys` tops out at F in practice. Instead
// size it per quartet, mirroring the HGP/OS EriScratch pattern: a thread-local
// std::vector grown only when the active (lAB*+1)x(lCD*+1) dimensions change,
// reused across quartets. Under Auto the dimension is constant so it resizes
// once per thread then pure-reuses. Index layout matches the old C array,
// [ax][ay][az][cx][cy][cz] row-major, so the recurrence reads/writes are
// unchanged bit-for-bit.
namespace
{
    struct RysScratch
    {
        // Six-axis dims/strides/index shared with OS and HGP; Rys adds no Boys
        // `m` axis and no HRR sub-buffers, so the layout is the whole geometry.
        HartreeFock::Integrals::SpatialQuartetLayout layout;
        std::size_t size = 0;
        std::vector<double> buf;
        double *data = nullptr;

        // Size the 6D accumulator for one quartet. Dimensions are the total
        // bra/ket angular momentum per axis plus one (indices run 0..lAB*,
        // 0..lCD*). HRR reads one cell beyond the active index along the swept
        // axis, which stays within [0, lAB*] / [0, lCD*], so these dims suffice.
        void resize_for_quartet(
            int lABx, int lABy, int lABz,
            int lCDx, int lCDy, int lCDz)
        {
            const std::size_t needed =
                layout.configure(lABx, lABy, lABz, lCDx, lCDy, lCDz);
            if (buf.size() != needed)
                buf.resize(needed);
            size = needed;
            data = buf.data();
        }

        std::size_t index(int ax, int ay, int az, int cx, int cy, int cz) const noexcept
        {
            return layout.spatial_index(ax, ay, az, cx, cy, cz);
        }

        double &at(int ax, int ay, int az, int cx, int cy, int cz) noexcept
        {
            return data[index(ax, ay, az, cx, cy, cz)];
        }
    };

    thread_local RysScratch g_rys_scratch;
} // namespace

// ─── Schwarz screening table ──────────────────────────────────────────────────
//
// Q(i,j) = sqrt((ij|ij)) — identical to os.cpp's _compute_schwarz_table.
// Declared here; uses _rys_contracted_eri internally once rys.cpp is complete.
// For now, forward-declare and implement after the ERI functions.

static Eigen::MatrixXd _rys_schwarz_table(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    std::size_t nbasis,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops);

namespace
{
    using SymOps = std::vector<HartreeFock::SignedAOSymOp>;

    struct PairOrbitElem
    {
        std::size_t i = 0;
        std::size_t j = 0;
        int sign = 1;
    };

    struct QuartetOrbitElem
    {
        std::size_t i = 0;
        std::size_t j = 0;
        std::size_t k = 0;
        std::size_t l = 0;
        int sign = 1;
    };

    static bool use_symmetry_ops(const SymOps *sym_ops)
    {
        return sym_ops != nullptr && sym_ops->size() > 1;
    }

    // ─── Shell-quartet iteration support (H-10 step A3, Auto path) ───────────
    //
    // Reconstruct the shell grouping from the per-AO shell_pairs list so the
    // Auto _compute_2e_auto build can iterate at shell-quartet granularity.
    // build_shellpairs emits every diagonal pair (i,i), so each AO i appears as
    // some pair's A side with A._index == i; runs of AOs sharing the same Shell*
    // (contiguous by construction) form the groups. Mirrors the OS/HGP
    // shell_groups_from_pairs; engine-local because the helpers live in this
    // translation unit's anonymous namespace.
    struct RysShellGroup
    {
        std::size_t first_ao = 0;     // _index of component 0
        std::size_t n_components = 0; // (L+1)(L+2)/2
    };

    static std::vector<RysShellGroup> shell_groups_from_pairs(
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::size_t nbasis,
        std::vector<const HartreeFock::ContractedView *> &ao_views)
    {
        ao_views.assign(nbasis, nullptr);
        for (const auto &sp : shell_pairs)
        {
            if (sp.A._index < nbasis)
                ao_views[sp.A._index] = &sp.A;
            if (sp.B._index < nbasis)
                ao_views[sp.B._index] = &sp.B;
        }

        std::vector<RysShellGroup> groups;
        const HartreeFock::Shell *current = nullptr;
        for (std::size_t ao = 0; ao < nbasis; ++ao)
        {
            const HartreeFock::ContractedView *view = ao_views[ao];
            const HartreeFock::Shell *shell = view ? view->_shell : nullptr;
            if (groups.empty() || shell != current)
            {
                groups.push_back(RysShellGroup{ao, 1});
                current = shell;
            }
            else
            {
                ++groups.back().n_components;
            }
        }
        return groups;
    }

    static void canonicalize_pair(std::size_t &i, std::size_t &j)
    {
        if (i > j)
            std::swap(i, j);
    }

    static void canonicalize_quartet(
        std::size_t &i, std::size_t &j,
        std::size_t &k, std::size_t &l)
    {
        canonicalize_pair(i, j);
        canonicalize_pair(k, l);
        if (std::tie(i, j) > std::tie(k, l))
        {
            std::swap(i, k);
            std::swap(j, l);
        }
    }

    static bool append_pair_orbit(
        std::vector<PairOrbitElem> &orbit,
        std::size_t i, std::size_t j, int sign)
    {
        for (const auto &elem : orbit)
        {
            if (elem.i == i && elem.j == j)
                return elem.sign == sign;
        }
        orbit.push_back({i, j, sign});
        return true;
    }

    static bool append_quartet_orbit(
        std::vector<QuartetOrbitElem> &orbit,
        std::size_t i, std::size_t j,
        std::size_t k, std::size_t l,
        int sign)
    {
        for (const auto &elem : orbit)
        {
            if (elem.i == i && elem.j == j &&
                elem.k == k && elem.l == l)
                return elem.sign == sign;
        }
        orbit.push_back({i, j, k, l, sign});
        return true;
    }

    static std::pair<std::vector<PairOrbitElem>, bool> build_pair_orbit(
        std::size_t i, std::size_t j, const SymOps &sym_ops)
    {
        // Symmetry replication is shared with the OS engine: identify the
        // canonical pair once, then reuse it across the whole symmetry orbit.
        std::vector<PairOrbitElem> orbit;
        orbit.reserve(sym_ops.size());

        for (const auto &op : sym_ops)
        {
            std::size_t ii = static_cast<std::size_t>(op.ao_map[i]);
            std::size_t jj = static_cast<std::size_t>(op.ao_map[j]);
            const int sign =
                static_cast<int>(op.ao_sign[i]) *
                static_cast<int>(op.ao_sign[j]);
            canonicalize_pair(ii, jj);
            if (!append_pair_orbit(orbit, ii, jj, sign))
                return {orbit, true};
        }

        std::sort(
            orbit.begin(), orbit.end(),
            [](const PairOrbitElem &a, const PairOrbitElem &b)
            {
                return std::tie(a.i, a.j) < std::tie(b.i, b.j);
            });
        return {orbit, false};
    }

    static std::pair<std::vector<QuartetOrbitElem>, bool> build_quartet_orbit(
        std::size_t i, std::size_t j,
        std::size_t k, std::size_t l,
        const SymOps &sym_ops)
    {
        // A sign conflict inside the orbit means the quartet vanishes by
        // symmetry, so the caller can skip the expensive recurrence entirely.
        std::vector<QuartetOrbitElem> orbit;
        orbit.reserve(sym_ops.size());

        for (const auto &op : sym_ops)
        {
            std::size_t ii = static_cast<std::size_t>(op.ao_map[i]);
            std::size_t jj = static_cast<std::size_t>(op.ao_map[j]);
            std::size_t kk = static_cast<std::size_t>(op.ao_map[k]);
            std::size_t ll = static_cast<std::size_t>(op.ao_map[l]);
            const int sign =
                static_cast<int>(op.ao_sign[i]) *
                static_cast<int>(op.ao_sign[j]) *
                static_cast<int>(op.ao_sign[k]) *
                static_cast<int>(op.ao_sign[l]);
            canonicalize_quartet(ii, jj, kk, ll);
            if (!append_quartet_orbit(orbit, ii, jj, kk, ll, sign))
                return {orbit, true};
        }

        std::sort(
            orbit.begin(), orbit.end(),
            [](const QuartetOrbitElem &a, const QuartetOrbitElem &b)
            {
                return std::tie(a.i, a.j, a.k, a.l) <
                       std::tie(b.i, b.j, b.k, b.l);
            });
        return {orbit, false};
    }

    static void write_eri_permutations(
        std::vector<double> &eri,
        std::size_t nb, std::size_t nb2, std::size_t nb3,
        std::size_t i, std::size_t j,
        std::size_t k, std::size_t l,
        double val)
    {
        auto write_slot = [&](std::size_t idx)
        {
#ifdef USE_OPENMP
#pragma omp atomic write
#endif
            eri[idx] = val;
        };

        write_slot(i * nb3 + j * nb2 + k * nb + l);
        write_slot(j * nb3 + i * nb2 + k * nb + l);
        write_slot(i * nb3 + j * nb2 + l * nb + k);
        write_slot(j * nb3 + i * nb2 + l * nb + k);
        write_slot(k * nb3 + l * nb2 + i * nb + j);
        write_slot(l * nb3 + k * nb2 + i * nb + j);
        write_slot(k * nb3 + l * nb2 + j * nb + i);
        write_slot(l * nb3 + k * nb2 + j * nb + i);
    }

} // namespace

// Auto-dispatch engine selection: three-way OS / HGP / Rys, keyed on the
// quartet's angular-momentum bucket (L_AB, L_CD).
//
// The region table below is the calibration result emitted by
// scripts/fit_auto_dispatch.py (the `region_table` / generated C++ in
// docs/auto_dispatch_fit.json), derived as "pick the engine with the lowest
// cross-case median per-quartet time in that bucket" over the benchmark in
// tests/auto_dispatch_benchmark.cpp. It is a dense lookup, not a hand-fitted
// inequality, because the OS/HGP/Rys boundaries are irregular and move when the
// engines are optimized — keeping the table verbatim from the fitter avoids
// drift. After re-benchmarking and re-running the fitter, regenerate this table
// from docs/auto_dispatch_fit.json's `rule_in_code`.
//
// Current shape (median of 9 runs, refit 2026-10-26 after the fast Rys root
// finder and HGP's batched Boys calls):
//   - HGP wins the low/mid-L bulk (incl. the L_AB+L_CD<=1 corner).
//   - Rys wins 14 high-L buckets: L_CD = 8 for L_AB >= 2, (4,7)-(8,7) and
//     (7,6)/(8,6). Most are measured only on He/cc-pV5Z; some are within
//     2-3 % of HGP.
//   - OS wins no bucket any more; it stays in the menu for the comparators.
static constexpr int kAutoMaxL = 8;
static constexpr HartreeFock::IntegralMethod
    kAutoEngine[kAutoMaxL + 1][kAutoMaxL + 1] = {
        // L_CD =  0    1    2    3    4    5    6    7    8
        /*L_AB=0*/ {HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople},
        /*L_AB=1*/ {HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople},
        /*L_AB=2*/ {HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::RysQuadrature},
        /*L_AB=3*/ {HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::RysQuadrature},
        /*L_AB=4*/ {HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::RysQuadrature, HartreeFock::IntegralMethod::RysQuadrature},
        /*L_AB=5*/ {HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::RysQuadrature, HartreeFock::IntegralMethod::RysQuadrature},
        /*L_AB=6*/ {HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::RysQuadrature, HartreeFock::IntegralMethod::RysQuadrature},
        /*L_AB=7*/ {HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::RysQuadrature, HartreeFock::IntegralMethod::RysQuadrature, HartreeFock::IntegralMethod::RysQuadrature},
        /*L_AB=8*/ {HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::HeadGordonPople, HartreeFock::IntegralMethod::RysQuadrature, HartreeFock::IntegralMethod::RysQuadrature, HartreeFock::IntegralMethod::RysQuadrature},
};

// Look up the calibrated engine for a quartet bucket. L beyond the benchmarked
// reach (kAutoMaxL) is clamped to the table edge; the table edges already
// capture the asymptotic high-L preference.
static inline HartreeFock::IntegralMethod _auto_engine(int L_AB, int L_CD) noexcept
{
    if (L_AB < 0)
        L_AB = 0;
    if (L_CD < 0)
        L_CD = 0;
    if (L_AB > kAutoMaxL)
        L_AB = kAutoMaxL;
    if (L_CD > kAutoMaxL)
        L_CD = kAutoMaxL;
    return kAutoEngine[L_AB][L_CD];
}

static double _auto_contracted_eri(
    const HartreeFock::ShellPair &spAB,
    const HartreeFock::ShellPair &spCD,
    int lAx, int lAy, int lAz,
    int lBx, int lBy, int lBz,
    int lCx, int lCy, int lCz,
    int lDx, int lDy, int lDz,
    HartreeFock::ERIKernel kernel,
    double omega) noexcept
{
    const int L_AB = spAB.A._cartesian[0] + spAB.A._cartesian[1] + spAB.A._cartesian[2] +
                     spAB.B._cartesian[0] + spAB.B._cartesian[1] + spAB.B._cartesian[2];
    const int L_CD = spCD.A._cartesian[0] + spCD.A._cartesian[1] + spCD.A._cartesian[2] +
                     spCD.B._cartesian[0] + spCD.B._cartesian[1] + spCD.B._cartesian[2];

    switch (_auto_engine(L_AB, L_CD))
    {
    case HartreeFock::IntegralMethod::RysQuadrature:
        return HartreeFock::RysQuad::_rys_contracted_eri(
            spAB, spCD, lAx, lAy, lAz, lBx, lBy, lBz, lCx, lCy, lCz, lDx, lDy, lDz, kernel, omega);
    case HartreeFock::IntegralMethod::ObaraSaika:
        return HartreeFock::ObaraSaika::_contracted_eri_elem(
            spAB, spCD, lAx, lAy, lAz, lBx, lBy, lBz, lCx, lCy, lCz, lDx, lDy, lDz, kernel, omega);
    default:
        return HartreeFock::HeadGordonPople::_contracted_eri_elem(
            spAB, spCD, lAx, lAy, lAz, lBx, lBy, lBz, lCx, lCy, lCz, lDx, lDy, lDz, kernel, omega);
    }
}

// ─── HRR (reused from OS logic) ───────────────────────────────────────────────
//
// AB-HRR: transfer angular momentum from A to B using displacement AB.
// Operates in-place on the 6D W[ax][ay][az][cx][cy][cz] buffer.
// After the sweep, W[lAx][lAy][lAz][cx][cy][cz] holds (lA,lB | cx,cy,cz, 0).
//
// Transfer rule: [a, b+1 | c, d] = [a+1, b | c, d] + AB_q * [a, b | c, d]
//
// We apply the sweep independently for x, then y, then z, mirroring os.cpp's
// _eri_hrr_ab function.

static void _rys_hrr_ab(
    RysScratch &W,
    const int lAx, const int lAy, const int lAz,
    const int lBx, const int lBy, const int lBz,
    const int lCDx, const int lCDy, const int lCDz,
    const double ABx, const double ABy, const double ABz) noexcept
{
    for (int kz = 0; kz < lBz; ++kz)
        for (int ax = 0; ax <= lAx + lBx; ++ax)
            for (int ay = 0; ay <= lAy + lBy; ++ay)
                for (int az = 0; az <= lAz + lBz - kz - 1; ++az)
                    for (int cx = 0; cx <= lCDx; ++cx)
                        for (int cy = 0; cy <= lCDy; ++cy)
                            for (int cz = 0; cz <= lCDz; ++cz)
                                W.at(ax, ay, az, cx, cy, cz) =
                                    W.at(ax, ay, az + 1, cx, cy, cz) + ABz * W.at(ax, ay, az, cx, cy, cz);

    for (int ky = 0; ky < lBy; ++ky)
        for (int ax = 0; ax <= lAx + lBx; ++ax)
            for (int ay = 0; ay <= lAy + lBy - ky - 1; ++ay)
                for (int az = 0; az <= lAz; ++az)
                    for (int cx = 0; cx <= lCDx; ++cx)
                        for (int cy = 0; cy <= lCDy; ++cy)
                            for (int cz = 0; cz <= lCDz; ++cz)
                                W.at(ax, ay, az, cx, cy, cz) =
                                    W.at(ax, ay + 1, az, cx, cy, cz) + ABy * W.at(ax, ay, az, cx, cy, cz);

    for (int kx = 0; kx < lBx; ++kx)
        for (int ax = 0; ax <= lAx + lBx - kx - 1; ++ax)
            for (int ay = 0; ay <= lAy; ++ay)
                for (int az = 0; az <= lAz; ++az)
                    for (int cx = 0; cx <= lCDx; ++cx)
                        for (int cy = 0; cy <= lCDy; ++cy)
                            for (int cz = 0; cz <= lCDz; ++cz)
                                W.at(ax, ay, az, cx, cy, cz) =
                                    W.at(ax + 1, ay, az, cx, cy, cz) + ABx * W.at(ax, ay, az, cx, cy, cz);
}

// CD-HRR: transfer C→D using a 3D slice V0[cx][cy][cz].
// Mirrors _nuclear_hrr in os.cpp exactly.

static double _rys_hrr_cd(
    double V0[VRR_DIM][VRR_DIM][VRR_DIM],
    const int lCx, const int lCy, const int lCz,
    const int lDx, const int lDy, const int lDz,
    const double CDx, const double CDy, const double CDz) noexcept
{
    // Working copy
    double W[VRR_DIM][VRR_DIM][VRR_DIM];
    for (int cx = 0; cx <= lCx + lDx; ++cx)
        for (int cy = 0; cy <= lCy + lDy; ++cy)
            for (int cz = 0; cz <= lCz + lDz; ++cz)
                W[cx][cy][cz] = V0[cx][cy][cz];

    for (int kx = 0; kx < lDx; ++kx)
        for (int cx = 0; cx <= lCx + lDx - kx - 1; ++cx)
            for (int cy = 0; cy <= lCy + lDy; ++cy)
                for (int cz = 0; cz <= lCz + lDz; ++cz)
                    W[cx][cy][cz] = W[cx + 1][cy][cz] + CDx * W[cx][cy][cz];

    for (int ky = 0; ky < lDy; ++ky)
        for (int cy = 0; cy <= lCy + lDy - ky - 1; ++cy)
            for (int cz = 0; cz <= lCz + lDz; ++cz)
                W[lCx][cy][cz] = W[lCx][cy + 1][cz] + CDy * W[lCx][cy][cz];

    for (int kz = 0; kz < lDz; ++kz)
        for (int cz = 0; cz <= lCz + lDz - kz - 1; ++cz)
            W[lCx][lCy][cz] = W[lCx][lCy][cz + 1] + CDz * W[lCx][lCy][cz];

    return W[lCx][lCy][lCz];
}

// ─── Primitive ERI: B-0 seam (Phase B) ──────────────────────────────────────
//
// `_rys_eri_primitive` is split into three statics so the Rys shell-quartet
// hoist (Phase B) can later build the per-primitive-pair geometry once and the
// 6D `sum` once per shell quartet, then read each component's HRR out of it.
// In B-0 the three are simply called in sequence by `_rys_eri_primitive`, so
// the result is bitwise-identical to the previous single-function form (same
// arithmetic, same order).
//
//   _rys_eri_prep        — per-primitive-pair geometry (kernel-screened, rys_detail.h),
//                          independent of the Cartesian component split
//   _rys_eri_build_sum   — roots + per-root 1D VRR + 6D outer-product
//                          accumulation + prefactor scale, at a given box
//   _rys_eri_hrr_to_eri  — AB-HRR then CD-HRR readout to the scalar ERI

namespace
{
    // Roots + per-root 1D VRR + 6D outer-product accumulation + prefactor scale,
    // at the box (lABx..lCDz) using `n_roots` Rys roots. `sum` is sized and
    // zero-filled here.
    //
    // The root count is an explicit parameter, NOT derived from the box: the box
    // is per-axis (lABx..lCDz) but the Rys quadrature degree depends on the
    // quartet's *total* L = (L_A+L_B)+(L_C+L_D), capped per axis. Deriving n from
    // the summed per-axis box would over-count badly (a g max-box sums to L=48 ->
    // n=25, past RYS_MAX_ROOTS), so the caller passes the correct n. Per-
    // component, n = L_comp/2+1; the hoist passes the quartet n_max (Gauss
    // over-integration makes n_max >= n_comp exact for every component).
    static void _rys_eri_build_sum(
        const RysPrimGeom &g,
        const int lABx, const int lABy, const int lABz,
        const int lCDx, const int lCDy, const int lCDz,
        const int n_roots,
        RysScratch &sum) noexcept
    {
        const int n = n_roots;
        double t2[HartreeFock::Rys::RYS_MAX_ROOTS];
        double w[HartreeFock::Rys::RYS_MAX_ROOTS];
        HartreeFock::Rys::rys_roots_weights(n, g.T, t2, w);

        sum.resize_for_quartet(lABx, lABy, lABz, lCDx, lCDy, lCDz);
        std::fill(sum.buf.begin(), sum.buf.end(), 0.0);

        for (int r = 0; r < n; ++r)
        {
            const double u = t2[r];
            const double wr = w[r];

            const double B00 = 0.5 * g.inv_delta * u * g.b00_scale;
            const double B10 = 0.5 * g.inv_zetaAB * (1.0 - g.rho_over_zeta * u);
            const double B01 = 0.5 * g.inv_zetaCD * (1.0 - g.rho_over_eta * u);

            double Ix[VRR_DIM][VRR_DIM];
            double Iy[VRR_DIM][VRR_DIM];
            double Iz[VRR_DIM][VRR_DIM];

            _rys_vrr_1d(Ix, lABx, lCDx, g.PAx + u * g.WPx, g.QCx + u * g.WQx, B00, B10, B01);
            _rys_vrr_1d(Iy, lABy, lCDy, g.PAy + u * g.WPy, g.QCy + u * g.WQy, B00, B10, B01);
            _rys_vrr_1d(Iz, lABz, lCDz, g.PAz + u * g.WPz, g.QCz + u * g.WQz, B00, B10, B01);

            for (int ax = 0; ax <= lABx; ++ax)
                for (int ay = 0; ay <= lABy; ++ay)
                    for (int az = 0; az <= lABz; ++az)
                        for (int cx = 0; cx <= lCDx; ++cx)
                            for (int cy = 0; cy <= lCDy; ++cy)
                                for (int cz = 0; cz <= lCDz; ++cz)
                                    sum.at(ax, ay, az, cx, cy, cz) +=
                                        wr * Ix[ax][cx] * Iy[ay][cy] * Iz[az][cz];
        }

        for (int ax = 0; ax <= lABx; ++ax)
            for (int ay = 0; ay <= lABy; ++ay)
                for (int az = 0; az <= lABz; ++az)
                    for (int cx = 0; cx <= lCDx; ++cx)
                        for (int cy = 0; cy <= lCDy; ++cy)
                            for (int cz = 0; cz <= lCDz; ++cz)
                                sum.at(ax, ay, az, cx, cy, cz) *= g.prefac;
    }

    // AB-HRR (in place on `sum`) then CD-HRR readout to the scalar ERI for the
    // component (lA*,lB*,lC*,lD*). `sum` must already hold the contracted
    // (built) block at a box that covers this component (lAB* = lA*+lB*, etc.).
    static double _rys_eri_hrr_to_eri(
        RysScratch &sum,
        const int lAx, const int lAy, const int lAz,
        const int lBx, const int lBy, const int lBz,
        const int lCx, const int lCy, const int lCz,
        const int lDx, const int lDy, const int lDz,
        const double ABx, const double ABy, const double ABz,
        const double CDx, const double CDy, const double CDz) noexcept
    {
        const int lCDx = lCx + lDx, lCDy = lCy + lDy, lCDz = lCz + lDz;

        _rys_hrr_ab(sum,
                    lAx, lAy, lAz, lBx, lBy, lBz,
                    lCDx, lCDy, lCDz,
                    ABx, ABy, ABz);

        double V0_CD[VRR_DIM][VRR_DIM][VRR_DIM];
        for (int cx = 0; cx <= lCDx; ++cx)
            for (int cy = 0; cy <= lCDy; ++cy)
                for (int cz = 0; cz <= lCDz; ++cz)
                    V0_CD[cx][cy][cz] = sum.at(lAx, lAy, lAz, cx, cy, cz);

        return _rys_hrr_cd(V0_CD, lCx, lCy, lCz, lDx, lDy, lDz, CDx, CDy, CDz);
    }
} // namespace

double HartreeFock::RysQuad::_rys_eri_primitive(
    const HartreeFock::PrimitivePair &ppAB,
    const HartreeFock::PrimitivePair &ppCD,
    const int lAx, const int lAy, const int lAz,
    const int lBx, const int lBy, const int lBz,
    const int lCx, const int lCy, const int lCz,
    const int lDx, const int lDy, const int lDz,
    const double ABx, const double ABy, const double ABz,
    const double CDx, const double CDy, const double CDz,
    HartreeFock::ERIKernel kernel,
    double omega) noexcept
{
    const int lABx = lAx + lBx, lABy = lAy + lBy, lABz = lAz + lBz;
    const int lCDx = lCx + lDx, lCDy = lCy + lDy, lCDz = lCz + lDz;
    const int n = (lABx + lABy + lABz + lCDx + lCDy + lCDz) / 2 + 1;

    const RysPrimGeom geom = _rys_eri_prep(ppAB, ppCD, kernel, omega);

    RysScratch &sum = g_rys_scratch;
    _rys_eri_build_sum(geom, lABx, lABy, lABz, lCDx, lCDy, lCDz, n, sum);

    return _rys_eri_hrr_to_eri(sum,
                               lAx, lAy, lAz, lBx, lBy, lBz,
                               lCx, lCy, lCz, lDx, lDy, lDz,
                               ABx, ABy, ABz, CDx, CDy, CDz);
}

// ─── Contracted ERI ───────────────────────────────────────────────────────────

double HartreeFock::RysQuad::_rys_contracted_eri(
    const HartreeFock::ShellPair &spAB,
    const HartreeFock::ShellPair &spCD,
    const int lAx, const int lAy, const int lAz,
    const int lBx, const int lBy, const int lBz,
    const int lCx, const int lCy, const int lCz,
    const int lDx, const int lDy, const int lDz,
    HartreeFock::ERIKernel kernel,
    double omega) noexcept
{
    const double ABx = spAB.R[0], ABy = spAB.R[1], ABz = spAB.R[2];
    const double CDx = spCD.R[0], CDy = spCD.R[1], CDz = spCD.R[2];

    double eri = 0.0;
    for (const auto &ppAB : spAB.primitive_pairs)
        for (const auto &ppCD : spCD.primitive_pairs)
        {
            const double full =
                _rys_eri_primitive(ppAB, ppCD, lAx, lAy, lAz, lBx, lBy, lBz,
                                   lCx, lCy, lCz, lDx, lDy, lDz,
                                   ABx, ABy, ABz, CDx, CDy, CDz,
                                   HartreeFock::ERIKernel::Coulomb, 0.0);

            double value = full;
            if (kernel != HartreeFock::ERIKernel::Coulomb)
            {
                const double long_range =
                    _rys_eri_primitive(ppAB, ppCD, lAx, lAy, lAz, lBx, lBy, lBz,
                                       lCx, lCy, lCz, lDx, lDy, lDz,
                                       ABx, ABy, ABz, CDx, CDy, CDz,
                                       HartreeFock::ERIKernel::LongRange, omega);
                value = (kernel == HartreeFock::ERIKernel::LongRange) ? long_range : (full - long_range);
            }

            eri += ppAB.coeff_product * ppCD.coeff_product * value;
        }
    return eri;
}

// ─── Test hook (Phase B / B-1): box-size invariance of the 6D sum ────────────
//
// Fills `out` with the full per-primitive-pair 6D Rys `sum` buffer (row-major
// in RysScratch's stride convention: index = ((((ax*ay_dim+ay)*az_dim+az)*
// cx_dim+cx)*cy_dim+cy)*cz_dim+cz, with each *_dim = box+1), at a caller-given
// box and root count, BEFORE HRR. Filling the whole buffer once lets the caller
// read every coordinate from one build instead of rebuilding per cell.
//
// The root count is explicit (not box-derived) because it is the quartet's
// quadrature degree n = (L_AB_total + L_CD_total)/2 + 1 — the summed per-axis
// box would over-count (g max-box sums to L=48 -> n=25, past RYS_MAX_ROOTS). B-1
// builds twice per quartet/component: the max box with n_max and the component
// box with n_comp; box-invariance + Gauss over-integration require the two to
// agree at every component coordinate. ShortRange = Coulomb − LongRange,
// matching production. No production path calls this; it exists for
// tests/rys_box_invariance.cpp.
void HartreeFock::RysQuad::_build_sum_native_test(
    const HartreeFock::PrimitivePair &ppAB,
    const HartreeFock::PrimitivePair &ppCD,
    int lABx, int lABy, int lABz,
    int lCDx, int lCDy, int lCDz,
    int n_roots,
    HartreeFock::ERIKernel kernel,
    double omega,
    std::vector<double> &out) noexcept
{
    RysScratch &sum = g_rys_scratch;

    if (kernel == HartreeFock::ERIKernel::ShortRange)
    {
        // Build Coulomb, snapshot, then LongRange, and combine cell-wise
        // (matching production's full − long_range).
        const RysPrimGeom gc = _rys_eri_prep(ppAB, ppCD, HartreeFock::ERIKernel::Coulomb, 0.0);
        _rys_eri_build_sum(gc, lABx, lABy, lABz, lCDx, lCDy, lCDz, n_roots, sum);
        std::vector<double> coulomb(sum.buf.begin(), sum.buf.begin() + sum.size);

        const RysPrimGeom gl = _rys_eri_prep(ppAB, ppCD, HartreeFock::ERIKernel::LongRange, omega);
        _rys_eri_build_sum(gl, lABx, lABy, lABz, lCDx, lCDy, lCDz, n_roots, sum);

        out.assign(sum.size, 0.0);
        for (std::size_t i = 0; i < sum.size; ++i)
            out[i] = coulomb[i] - sum.buf[i];
        return;
    }

    const RysPrimGeom geom = _rys_eri_prep(ppAB, ppCD, kernel, omega);
    _rys_eri_build_sum(geom, lABx, lABy, lABz, lCDx, lCDy, lCDz, n_roots, sum);
    out.assign(sum.buf.begin(), sum.buf.begin() + sum.size);
}

// ─── Test hook (Phase B / B-2b): contract the 6D sum over primitive pairs ─────

namespace
{
    // Build one primitive pair's kernel-resolved 6D `sum` (the per-pair value
    // block) into `sum`, mirroring _rys_contracted_eri's per-pair composition:
    // Coulomb / LongRange are a single build; ShortRange = Coulomb − LongRange.
    static void _rys_build_pair_value_block(
        const HartreeFock::PrimitivePair &ppAB,
        const HartreeFock::PrimitivePair &ppCD,
        const int lABx, const int lABy, const int lABz,
        const int lCDx, const int lCDy, const int lCDz,
        const int n_roots,
        HartreeFock::ERIKernel kernel,
        double omega,
        RysScratch &sum,
        std::vector<double> &short_range_scratch) noexcept
    {
        if (kernel == HartreeFock::ERIKernel::ShortRange)
        {
            const RysPrimGeom gc =
                _rys_eri_prep(ppAB, ppCD, HartreeFock::ERIKernel::Coulomb, 0.0);
            _rys_eri_build_sum(gc, lABx, lABy, lABz, lCDx, lCDy, lCDz, n_roots, sum);
            short_range_scratch.assign(sum.buf.begin(), sum.buf.begin() + sum.size);

            const RysPrimGeom gl =
                _rys_eri_prep(ppAB, ppCD, HartreeFock::ERIKernel::LongRange, omega);
            _rys_eri_build_sum(gl, lABx, lABy, lABz, lCDx, lCDy, lCDz, n_roots, sum);

            for (std::size_t i = 0; i < sum.size; ++i)
                sum.buf[i] = short_range_scratch[i] - sum.buf[i];
            return;
        }

        const RysPrimGeom geom = _rys_eri_prep(ppAB, ppCD, kernel, omega);
        _rys_eri_build_sum(geom, lABx, lABy, lABz, lCDx, lCDy, lCDz, n_roots, sum);
    }

    // Contract the kernel-resolved 6D `sum` over every primitive pair of the two
    // shell pairs, weighted by coeff_product, into `acc` (sized box+1 per axis).
    // Rys analog of HGP's hgp_contract_a0c0. ShortRange is composed per pair.
    static void _rys_contract_sum(
        const HartreeFock::ShellPair &spAB,
        const HartreeFock::ShellPair &spCD,
        const int lABx, const int lABy, const int lABz,
        const int lCDx, const int lCDy, const int lCDz,
        const int n_roots,
        HartreeFock::ERIKernel kernel,
        double omega,
        std::vector<double> &acc) noexcept
    {
        RysScratch &sum = g_rys_scratch;
        std::vector<double> short_range_scratch;

        acc.clear();
        for (const auto &ppAB : spAB.primitive_pairs)
            for (const auto &ppCD : spCD.primitive_pairs)
            {
                _rys_build_pair_value_block(
                    ppAB, ppCD, lABx, lABy, lABz, lCDx, lCDy, lCDz,
                    n_roots, kernel, omega, sum, short_range_scratch);

                if (acc.size() != sum.size)
                    acc.assign(sum.size, 0.0);

                const double weight = ppAB.coeff_product * ppCD.coeff_product;
                for (std::size_t i = 0; i < sum.size; ++i)
                    acc[i] += weight * sum.buf[i];
            }
    }
} // namespace

void HartreeFock::RysQuad::_contract_sum_native_test(
    const HartreeFock::ShellPair &spAB,
    const HartreeFock::ShellPair &spCD,
    int lABx, int lABy, int lABz,
    int lCDx, int lCDy, int lCDz,
    int n_roots,
    HartreeFock::ERIKernel kernel,
    double omega,
    std::vector<double> &acc) noexcept
{
    _rys_contract_sum(spAB, spCD, lABx, lABy, lABz, lCDx, lCDy, lCDz,
                      n_roots, kernel, omega, acc);
}

double HartreeFock::RysQuad::_hrr_block_native_test(
    const std::vector<double> &block,
    int lAx, int lAy, int lAz,
    int lBx, int lBy, int lBz,
    int lCx, int lCy, int lCz,
    int lDx, int lDy, int lDz,
    double ABx, double ABy, double ABz,
    double CDx, double CDy, double CDz) noexcept
{
    const int lABx = lAx + lBx, lABy = lAy + lBy, lABz = lAz + lBz;
    const int lCDx = lCx + lDx, lCDy = lCy + lDy, lCDz = lCz + lDz;

    RysScratch &sum = g_rys_scratch;
    sum.resize_for_quartet(lABx, lABy, lABz, lCDx, lCDy, lCDz);
    std::copy(block.begin(), block.begin() + sum.size, sum.buf.begin());

    return _rys_eri_hrr_to_eri(sum,
                               lAx, lAy, lAz, lBx, lBy, lBz,
                               lCx, lCy, lCz, lDx, lDy, lDz,
                               ABx, ABy, ABz, CDx, CDy, CDz);
}

// ─── Test hook (Phase B / B-2c): norm-free max-box contract + per-comp readout ─

namespace
{
    // Stride layout for a max-box snapshot, independent of g_rys_scratch's later
    // per-component resizes. Same cz-fastest convention as RysScratch (Rys analog
    // of HGP's MaxBoxLayout).
    struct RysMaxBoxLayout
    {
        std::size_t ax_stride = 0, ay_stride = 0, az_stride = 0;
        std::size_t cx_stride = 0, cy_stride = 0, cz_stride = 0;

        RysMaxBoxLayout() = default;
        RysMaxBoxLayout(int lABx, int lABy, int lABz, int lCDx, int lCDy, int lCDz)
        {
            const int az_dim = lABz + 1, ay_dim = lABy + 1;
            const int cx_dim = lCDx + 1, cy_dim = lCDy + 1, cz_dim = lCDz + 1;
            cz_stride = 1;
            cy_stride = static_cast<std::size_t>(cz_dim) * cz_stride;
            cx_stride = static_cast<std::size_t>(cy_dim) * cy_stride;
            az_stride = static_cast<std::size_t>(cx_dim) * cx_stride;
            ay_stride = static_cast<std::size_t>(az_dim) * az_stride;
            ax_stride = static_cast<std::size_t>(ay_dim) * ay_stride;
        }
        std::size_t index(int ax, int ay, int az, int cx, int cy, int cz) const noexcept
        {
            return static_cast<std::size_t>(ax) * ax_stride +
                   static_cast<std::size_t>(ay) * ay_stride +
                   static_cast<std::size_t>(az) * az_stride +
                   static_cast<std::size_t>(cx) * cx_stride +
                   static_cast<std::size_t>(cy) * cy_stride +
                   static_cast<std::size_t>(cz) * cz_stride;
        }
    };

    // Gather one component's sub-box from a norm-free max-box snapshot (remapping
    // max strides -> component strides; both index the same logical coordinate),
    // HRR it, and return the scalar. The caller applies normA·normB·normC·normD
    // (invariant 2: the shared norm-free contraction carries no per-component
    // norm). Rys analog of hgp_hoist_readout_component.
    static double rys_hoist_readout_component(
        const RysMaxBoxLayout &src, const double *snapshot,
        int lAx, int lAy, int lAz, int lBx, int lBy, int lBz,
        int lCx, int lCy, int lCz, int lDx, int lDy, int lDz,
        double ABx, double ABy, double ABz,
        double CDx, double CDy, double CDz) noexcept
    {
        const int lABx = lAx + lBx, lABy = lAy + lBy, lABz = lAz + lBz;
        const int lCDx = lCx + lDx, lCDy = lCy + lDy, lCDz = lCz + lDz;

        RysScratch &dst = g_rys_scratch;
        dst.resize_for_quartet(lABx, lABy, lABz, lCDx, lCDy, lCDz);

        for (int ax = 0; ax <= lABx; ++ax)
            for (int ay = 0; ay <= lABy; ++ay)
                for (int az = 0; az <= lABz; ++az)
                    for (int cx = 0; cx <= lCDx; ++cx)
                        for (int cy = 0; cy <= lCDy; ++cy)
                            for (int cz = 0; cz <= lCDz; ++cz)
                                dst.at(ax, ay, az, cx, cy, cz) =
                                    snapshot[src.index(ax, ay, az, cx, cy, cz)];

        return _rys_eri_hrr_to_eri(dst,
                                   lAx, lAy, lAz, lBx, lBy, lBz,
                                   lCx, lCy, lCz, lDx, lDy, lDz,
                                   ABx, ABy, ABz, CDx, CDy, CDz);
    }

    static HartreeFock::ContractedView rys_normfree_view(
        const HartreeFock::ContractedView &v)
    {
        HartreeFock::ContractedView out = v;
        out._component_norm = 1.0;
        return out;
    }

    // Holds the once-per-shell-quartet shared norm-free 6D contraction(s) so any
    // surviving Cartesian component can read its ERI out cheaply (B-2d). Built at
    // the max box / n_max roots from norm-free component-0 views; readout applies
    // normA·normB·normC·normD. ShortRange snapshots Coulomb and LongRange and
    // subtracts per component. Contraction is deferred to the first prepare() so a
    // fully screened-out quartet pays nothing. Rys analog of HGP's HoistedQuartet.
    struct RysHoistedQuartet
    {
        // Norm-free views must outlive spAB/spCD (which hold references).
        HartreeFock::ContractedView nfA, nfB, nfC, nfD;
        HartreeFock::ShellPair spAB, spCD;
        double ABx, ABy, ABz, CDx, CDy, CDz;
        int maxAB, maxCD, n_roots;
        bool short_range;
        bool zero;        // ShortRange with omega<=0: identically zero
        bool prepared = false;
        std::vector<double> sum_primary;   // Coulomb (ShortRange) or `kernel`
        std::vector<double> sum_secondary; // LongRange (ShortRange only)
        RysMaxBoxLayout layout;

        RysHoistedQuartet(
            const HartreeFock::ContractedView &cvA0,
            const HartreeFock::ContractedView &cvB0,
            const HartreeFock::ContractedView &cvC0,
            const HartreeFock::ContractedView &cvD0,
            HartreeFock::ERIKernel kernel, double omega)
            : nfA(rys_normfree_view(cvA0)), nfB(rys_normfree_view(cvB0)),
              nfC(rys_normfree_view(cvC0)), nfD(rys_normfree_view(cvD0)),
              spAB(nfA, nfB), spCD(nfC, nfD)
        {
            ABx = spAB.R[0]; ABy = spAB.R[1]; ABz = spAB.R[2];
            CDx = spCD.R[0]; CDy = spCD.R[1]; CDz = spCD.R[2];
            const int LA = static_cast<int>(cvA0._shell->_shell);
            const int LB = static_cast<int>(cvB0._shell->_shell);
            const int LC = static_cast<int>(cvC0._shell->_shell);
            const int LD = static_cast<int>(cvD0._shell->_shell);
            maxAB = LA + LB;
            maxCD = LC + LD;
            // Quartet quadrature degree (NOT the summed per-axis box).
            n_roots = (maxAB + maxCD) / 2 + 1;
            short_range = (kernel == HartreeFock::ERIKernel::ShortRange);
            zero = (short_range && omega <= 0.0);
            kernel_ = kernel;
            omega_ = omega;
            layout = RysMaxBoxLayout(maxAB, maxAB, maxAB, maxCD, maxCD, maxCD);
        }

        void prepare()
        {
            if (prepared || zero)
                return;
            prepared = true;
            const HartreeFock::ERIKernel primary =
                short_range ? HartreeFock::ERIKernel::Coulomb : kernel_;
            _rys_contract_sum(spAB, spCD,
                              maxAB, maxAB, maxAB, maxCD, maxCD, maxCD,
                              n_roots, primary, omega_, sum_primary);
            if (short_range)
                _rys_contract_sum(spAB, spCD,
                                  maxAB, maxAB, maxAB, maxCD, maxCD, maxCD,
                                  n_roots, HartreeFock::ERIKernel::LongRange,
                                  omega_, sum_secondary);
        }

        // ERI for one Cartesian component (norm applied by caller's `norm`).
        double readout(
            int lAx, int lAy, int lAz, int lBx, int lBy, int lBz,
            int lCx, int lCy, int lCz, int lDx, int lDy, int lDz,
            double norm)
        {
            if (zero)
                return 0.0;
            prepare();
            double value = rys_hoist_readout_component(
                layout, sum_primary.data(),
                lAx, lAy, lAz, lBx, lBy, lBz, lCx, lCy, lCz, lDx, lDy, lDz,
                ABx, ABy, ABz, CDx, CDy, CDz);
            if (short_range)
                value -= rys_hoist_readout_component(
                    layout, sum_secondary.data(),
                    lAx, lAy, lAz, lBx, lBy, lBz, lCx, lCy, lCz, lDx, lDy, lDz,
                    ABx, ABy, ABz, CDx, CDy, CDz);
            return value * norm;
        }

    private:
        HartreeFock::ERIKernel kernel_;
        double omega_;
    };
} // namespace

void HartreeFock::RysQuad::_contract_maxbox_snapshot_native_test(
    const HartreeFock::ContractedView &cvA0,
    const HartreeFock::ContractedView &cvB0,
    const HartreeFock::ContractedView &cvC0,
    const HartreeFock::ContractedView &cvD0,
    int maxAB, int maxCD,
    HartreeFock::ERIKernel kernel,
    double omega,
    std::vector<double> &snapshot,
    double R_AB[3], double R_CD[3]) noexcept
{
    // Norm-free component-0 views: _component_norm = 1 so the contraction carries
    // no per-component norm (applied at readout). Same shell, same primitives.
    HartreeFock::ContractedView nfA = cvA0, nfB = cvB0, nfC = cvC0, nfD = cvD0;
    nfA._component_norm = nfB._component_norm =
        nfC._component_norm = nfD._component_norm = 1.0;

    const HartreeFock::ShellPair spAB(nfA, nfB);
    const HartreeFock::ShellPair spCD(nfC, nfD);

    // n_max is the quartet quadrature degree (L_AB_total + L_CD_total)/2 + 1, NOT
    // the summed per-axis box: the per-axis max box is (maxAB,maxAB,maxAB,maxCD,
    // maxCD,maxCD), but the quadrature degree uses the *total* L per bra/ket,
    // which for the max box is maxAB (bra) + maxCD (ket).
    const int n_roots = (maxAB + maxCD) / 2 + 1;

    HartreeFock::RysQuad::_contract_sum_native_test(
        spAB, spCD,
        maxAB, maxAB, maxAB, maxCD, maxCD, maxCD,
        n_roots, kernel, omega, snapshot);

    R_AB[0] = spAB.R[0]; R_AB[1] = spAB.R[1]; R_AB[2] = spAB.R[2];
    R_CD[0] = spCD.R[0]; R_CD[1] = spCD.R[1]; R_CD[2] = spCD.R[2];
}

double HartreeFock::RysQuad::_maxbox_readout_native_test(
    const std::vector<double> &snapshot,
    int maxAB, int maxCD,
    const HartreeFock::ContractedView &cvA,
    const HartreeFock::ContractedView &cvB,
    const HartreeFock::ContractedView &cvC,
    const HartreeFock::ContractedView &cvD,
    const double R_AB[3], const double R_CD[3]) noexcept
{
    const RysMaxBoxLayout layout(maxAB, maxAB, maxAB, maxCD, maxCD, maxCD);

    const int lAx = cvA._cartesian[0], lAy = cvA._cartesian[1], lAz = cvA._cartesian[2];
    const int lBx = cvB._cartesian[0], lBy = cvB._cartesian[1], lBz = cvB._cartesian[2];
    const int lCx = cvC._cartesian[0], lCy = cvC._cartesian[1], lCz = cvC._cartesian[2];
    const int lDx = cvD._cartesian[0], lDy = cvD._cartesian[1], lDz = cvD._cartesian[2];

    const double raw = rys_hoist_readout_component(
        layout, snapshot.data(),
        lAx, lAy, lAz, lBx, lBy, lBz, lCx, lCy, lCz, lDx, lDy, lDz,
        R_AB[0], R_AB[1], R_AB[2], R_CD[0], R_CD[1], R_CD[2]);

    return raw * cvA._component_norm * cvB._component_norm *
           cvC._component_norm * cvD._component_norm;
}

// ─── Hoisted block entry (Phase B / B-2d) ─────────────────────────────────────
//
// Fill `block` with every component ERI of one shell quartet via a single
// norm-free max-box contraction (RysHoistedQuartet), lazily built on the first
// component read. Pointer-array form so the Auto path (B-3) can feed its non-
// contiguous ao_views table directly; same output contract and ≤1e-13
// equivalence to the per-component `_rys_contracted_eri` path. Not yet wired
// into any production entry point (that is B-3/B-4).

void HartreeFock::RysQuad::_contracted_eri_block_hoisted_views(
    const HartreeFock::ContractedView *const *viewsA, std::size_t nA,
    const HartreeFock::ContractedView *const *viewsB, std::size_t nB,
    const HartreeFock::ContractedView *const *viewsC, std::size_t nC,
    const HartreeFock::ContractedView *const *viewsD, std::size_t nD,
    HartreeFock::ERIKernel kernel,
    double omega,
    double *block) noexcept
{
    const std::size_t nCD = nC * nD;

    RysHoistedQuartet quartet(*viewsA[0], *viewsB[0], *viewsC[0], *viewsD[0],
                              kernel, omega);

    for (std::size_t a = 0; a < nA; ++a)
    {
        const HartreeFock::ContractedView &cvA = *viewsA[a];
        const int lAx = cvA._cartesian[0], lAy = cvA._cartesian[1], lAz = cvA._cartesian[2];
        for (std::size_t b = 0; b < nB; ++b)
        {
            const HartreeFock::ContractedView &cvB = *viewsB[b];
            const int lBx = cvB._cartesian[0], lBy = cvB._cartesian[1], lBz = cvB._cartesian[2];
            const double normAB = cvA._component_norm * cvB._component_norm;

            for (std::size_t c = 0; c < nC; ++c)
            {
                const HartreeFock::ContractedView &cvC = *viewsC[c];
                const int lCx = cvC._cartesian[0], lCy = cvC._cartesian[1], lCz = cvC._cartesian[2];
                for (std::size_t d = 0; d < nD; ++d)
                {
                    const HartreeFock::ContractedView &cvD = *viewsD[d];
                    const int lDx = cvD._cartesian[0], lDy = cvD._cartesian[1], lDz = cvD._cartesian[2];
                    const double norm = normAB * cvC._component_norm * cvD._component_norm;

                    block[(a * nB + b) * nCD + (c * nD + d)] = quartet.readout(
                        lAx, lAy, lAz, lBx, lBy, lBz,
                        lCx, lCy, lCz, lDx, lDy, lDz, norm);
                }
            }
        }
    }
}

void HartreeFock::RysQuad::_contracted_eri_block_hoisted(
    const HartreeFock::Basis &basis,
    const ShellGroup &gA, const ShellGroup &gB,
    const ShellGroup &gC, const ShellGroup &gD,
    HartreeFock::ERIKernel kernel,
    double omega,
    double *block) noexcept
{
    std::vector<const HartreeFock::ContractedView *> pA(gA.n_components);
    std::vector<const HartreeFock::ContractedView *> pB(gB.n_components);
    std::vector<const HartreeFock::ContractedView *> pC(gC.n_components);
    std::vector<const HartreeFock::ContractedView *> pD(gD.n_components);
    for (std::size_t a = 0; a < gA.n_components; ++a)
        pA[a] = &basis._basis_functions[gA.first_ao + a];
    for (std::size_t b = 0; b < gB.n_components; ++b)
        pB[b] = &basis._basis_functions[gB.first_ao + b];
    for (std::size_t c = 0; c < gC.n_components; ++c)
        pC[c] = &basis._basis_functions[gC.first_ao + c];
    for (std::size_t d = 0; d < gD.n_components; ++d)
        pD[d] = &basis._basis_functions[gD.first_ao + d];

    HartreeFock::RysQuad::_contracted_eri_block_hoisted_views(
        pA.data(), gA.n_components, pB.data(), gB.n_components,
        pC.data(), gC.n_components, pD.data(), gD.n_components,
        kernel, omega, block);
}

// ─── Schwarz screening (mirrors os.cpp _compute_schwarz_table) ────────────────

static Eigen::MatrixXd _rys_schwarz_table(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(nbasis, nbasis);
    const bool use_sym = use_symmetry_ops(sym_ops);

    for (const auto &sp : shell_pairs)
    {
        const std::size_t i = sp.A._index;
        const std::size_t j = sp.B._index;
        std::vector<PairOrbitElem> orbit;

        if (use_sym)
        {
            auto [orb, forced_zero] = build_pair_orbit(i, j, *sym_ops);
            orbit = std::move(orb);
            // Q(i,j) = sqrt((ij|ij)) is a diagonal two-electron bound, so the
            // pair phase cancels between bra and ket. A pair that looks odd for
            // one-electron matrices is still valid here and must not be
            // screened out.
            (void)forced_zero;
            if (orbit.front().i != i || orbit.front().j != j)
                continue;
        }

        const int lAx = sp.A._cartesian[0], lAy = sp.A._cartesian[1], lAz = sp.A._cartesian[2];
        const int lBx = sp.B._cartesian[0], lBy = sp.B._cartesian[1], lBz = sp.B._cartesian[2];

        const double val = HartreeFock::RysQuad::_rys_contracted_eri(
            sp, sp, lAx, lAy, lAz, lBx, lBy, lBz, lAx, lAy, lAz, lBx, lBy, lBz);

        const double q = std::sqrt(std::abs(val));
        if (!use_sym)
        {
            Q(i, j) = Q(j, i) = q;
            continue;
        }

        for (const auto &elem : orbit)
        {
            Q(elem.i, elem.j) = q;
            Q(elem.j, elem.i) = q;
        }
    }
    return Q;
}

std::vector<double> HartreeFock::RysQuad::_compute_2e(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    const std::size_t nb = nbasis;
    const std::size_t nb2 = nb * nb;
    const std::size_t nb3 = nb * nb * nb;
    const bool use_sym = use_symmetry_ops(sym_ops);

    const Eigen::MatrixXd Q = _rys_schwarz_table(shell_pairs, nb, sym_ops);
    std::vector<double> eri(nb * nb * nb * nb, 0.0);

    const std::size_t npairs = shell_pairs.size();

    // Flatten the upper-triangle (p,q) iteration space for load balance; see
    // ObaraSaika::_compute_2e for the rationale and the closed-form t->(p,q)
    // inversion. The scatter is store-only, so the tensor is independent of
    // visitation order and this stays bitwise-identical to the serial-row form.
    const std::size_t ntri = npairs * (npairs + 1) / 2;
    const auto tri_base = [npairs](std::size_t r) -> std::size_t
    { return r * npairs - r * (r - 1) / 2; };

    // MPI: each rank takes every size-th (p,q) pair and fills a disjoint set of
    // canonical entries (with their permutations and symmetry orbit); the
    // allreduce(SUM) after the loop merges them exactly. Serial: rank 0 of 1,
    // the full loop and a no-op reduce. Same scheme as os.cpp.
    const int mpi_rank = HartreeFock::Mpi::rank();
    const int mpi_size = HartreeFock::Mpi::size();

#pragma omp parallel for schedule(dynamic, 64)
    for (std::size_t t = 0; t < ntri; ++t)
    {
        if (mpi_size > 1 &&
            static_cast<int>(t % static_cast<std::size_t>(mpi_size)) != mpi_rank)
            continue;
        long long pp = static_cast<long long>(std::floor(
            (static_cast<double>(2 * npairs + 1) -
             std::sqrt(static_cast<double>(2 * npairs + 1) *
                           static_cast<double>(2 * npairs + 1) -
                       8.0 * static_cast<double>(t))) /
            2.0));
        if (pp < 0)
            pp = 0;
        while (pp > 0 && tri_base(static_cast<std::size_t>(pp)) > t)
            --pp;
        while (static_cast<std::size_t>(pp) + 1 < npairs &&
               tri_base(static_cast<std::size_t>(pp) + 1) <= t)
            ++pp;
        const std::size_t p = static_cast<std::size_t>(pp);
        const std::size_t q = p + (t - tri_base(p));

        const auto &spAB = shell_pairs[p];
        const std::size_t i = spAB.A._index;
        const std::size_t j = spAB.B._index;
        const int lAx = spAB.A._cartesian[0], lAy = spAB.A._cartesian[1], lAz = spAB.A._cartesian[2];
        const int lBx = spAB.B._cartesian[0], lBy = spAB.B._cartesian[1], lBz = spAB.B._cartesian[2];

        const auto &spCD = shell_pairs[q];
        const std::size_t k = spCD.A._index;
        const std::size_t l = spCD.B._index;
        std::vector<QuartetOrbitElem> orbit;
        if (Q(i, j) * Q(k, l) < tol_eri)
            continue;

        if (use_sym)
        {
            auto [orb, forced_zero] =
                build_quartet_orbit(i, j, k, l, *sym_ops);
            if (forced_zero)
                continue;
            orbit = std::move(orb);
            if (orbit.front().i != i || orbit.front().j != j ||
                orbit.front().k != k || orbit.front().l != l)
                continue;
        }

        const int lCx = spCD.A._cartesian[0], lCy = spCD.A._cartesian[1], lCz = spCD.A._cartesian[2];
        const int lDx = spCD.B._cartesian[0], lDy = spCD.B._cartesian[1], lDz = spCD.B._cartesian[2];
        const double val = HartreeFock::RysQuad::_rys_contracted_eri(
            spAB, spCD,
            lAx, lAy, lAz, lBx, lBy, lBz,
            lCx, lCy, lCz, lDx, lDy, lDz,
            kernel, omega);

        if (!use_sym)
        {
            write_eri_permutations(eri, nb, nb2, nb3, i, j, k, l, val);
            continue;
        }

        for (const auto &elem : orbit)
        {
            write_eri_permutations(
                eri, nb, nb2, nb3,
                elem.i, elem.j, elem.k, elem.l,
                static_cast<double>(elem.sign) * val);
        }
    }

    HartreeFock::Mpi::allreduce_inplace(eri.data(), eri.size());
    return eri;
}

std::vector<double> HartreeFock::RysQuad::_compute_2e_auto(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    const std::size_t nb = nbasis;
    const std::size_t nb2 = nb * nb;
    const std::size_t nb3 = nb * nb * nb;
    const bool use_sym = use_symmetry_ops(sym_ops);

    // Use the shared HGP Schwarz table instead of _rys_schwarz_table:
    // profiling showed the Rys variant was 4-5x slower and accounted for
    // the entire Auto-vs-HGP Fock-build gap. The Schwarz bound is
    // engine-independent at the value level, so this is a pure speed swap.
    const std::vector<double> Q = HartreeFock::Screening::schwarz_table_hgp(
        shell_pairs, nb, sym_ops);
    std::vector<double> eri(nb * nb * nb * nb, 0.0);

    // H-10 step A3/A4-3: iterate the default Auto path at *shell-quartet*
    // granularity instead of per Cartesian-AO. Reconstruct the shell grouping
    // from the per-AO shell_pairs list and form the upper triangle of *shell*
    // pairs. Per-component Schwarz screening, symmetry orbit, and the 8-fold
    // store-only scatter run in the inner component loops unchanged.
    //
    // The engine choice keys on shell-level total L, so it is constant across a
    // shell quartet's components. Both the HGP- and Rys-chosen quartets route
    // through their respective hoisted block (one shared contraction per quartet +
    // cheap per-component readout) instead of re-running the per-primitive
    // contraction per component: HGP via _contracted_eri_block_hoisted_views (A4-3),
    // Rys via RysQuad::_contracted_eri_block_hoisted_views (B-3). OS-chosen
    // quartets stay on the per-component _auto_contracted_eri path (OS-A4 hoists
    // inside _contracted_eri, not at this seam). The hoisted block is computed
    // lazily on the first surviving component, so a fully screened quartet pays
    // nothing.
    //
    // Not bitwise vs the per-AO build for hoisted d-/g-shell quartets: the hoist
    // applies _component_norm after HRR while the per-component path folds it in
    // before contraction (and, for Rys, the n_max root count differs from
    // n_comp), so they round differently at the last FP bit (~1e-15). Gated by
    // planck-os-block-kernel's hoisted arm, planck-rys-box-invariance (Rys block),
    // and the Auto-vs-OS check in planck-compute-2e (1e-12). Store-only scatter
    // keeps the tensor independent of visitation order. The per-component
    // (k,l) >=_lex (i,j) check reproduces the old flat-pair q >= p ordering exactly.
    std::vector<const HartreeFock::ContractedView *> ao_views;
    const std::vector<RysShellGroup> groups =
        shell_groups_from_pairs(shell_pairs, nb, ao_views);
    const std::size_t ngroups = groups.size();

    struct GroupPair
    {
        std::size_t a;
        std::size_t b;
    };
    std::vector<GroupPair> group_pairs;
    group_pairs.reserve(ngroups * (ngroups + 1) / 2);
    for (std::size_t sa = 0; sa < ngroups; ++sa)
        for (std::size_t sb = sa; sb < ngroups; ++sb)
            group_pairs.push_back({sa, sb});

    const std::size_t ngp = group_pairs.size();

    // MPI: each rank takes every size-th bra and fills a disjoint set of
    // canonical entries (with their permutations and symmetry orbit); the
    // allreduce(SUM) after the loop merges them exactly. Serial: rank 0 of 1,
    // the full loop and a no-op reduce. Same scheme as os.cpp.
    const int mpi_rank = HartreeFock::Mpi::rank();
    const int mpi_size = HartreeFock::Mpi::size();

    std::vector<const HartreeFock::ShellPair *> pair_of(nb * nb, nullptr);
    for (const auto &sp : shell_pairs)
    {
        const std::size_t ia = sp.A._index;
        const std::size_t ib = sp.B._index;
        pair_of[ia * nb + ib] = &sp;
        pair_of[ib * nb + ia] = &sp;
    }
    std::vector<int> group_L(ngroups, 0);
    std::vector<double> norm_ratio(nb, 1.0);
    for (std::size_t g = 0; g < ngroups; ++g)
    {
        const HartreeFock::ContractedView &first = *ao_views[groups[g].first_ao];
        const auto &c = first._cartesian;
        group_L[g] = c[0] + c[1] + c[2];
        for (std::size_t comp = 0; comp < groups[g].n_components; ++comp)
            norm_ratio[groups[g].first_ao + comp] =
                ao_views[groups[g].first_ao + comp]->_component_norm / first._component_norm;
    }
    std::vector<double> qmax(ngp, 0.0);
    for (std::size_t gp = 0; gp < ngp; ++gp)
    {
        const RysShellGroup &gA = groups[group_pairs[gp].a];
        const RysShellGroup &gB = groups[group_pairs[gp].b];
        double m = 0.0;
        for (std::size_t ca = 0; ca < gA.n_components; ++ca)
        {
            const std::size_t i = ao_views[gA.first_ao + ca]->_index;
            for (std::size_t cb = 0; cb < gB.n_components; ++cb)
            {
                const std::size_t j = ao_views[gB.first_ao + cb]->_index;
                m = std::max(m, Q[i * nb + j]);
            }
        }
        qmax[gp] = m;
    }

#pragma omp parallel
    {
        auto block = HartreeFock::Integrals::auto_block_kernel();
        HartreeFock::Integrals::BlockEriRequest request;
        request.norm_ratio = norm_ratio.data();
        request.kernel = kernel;
        request.omega = omega;
        std::vector<double> hoist_block;

#pragma omp for schedule(dynamic, 8)
        for (std::size_t bra = 0; bra < ngp; ++bra)
        {
            if (mpi_size > 1 &&
                static_cast<int>(bra % static_cast<std::size_t>(mpi_size)) != mpi_rank)
                continue;
            const std::size_t sa = group_pairs[bra].a;
            const std::size_t sb = group_pairs[bra].b;
            const RysShellGroup &gA = groups[sa];
            const RysShellGroup &gB = groups[sb];

            // Groups are AO-contiguous, so any ket pair with sc < sa has k < i
            // for every component and holds no canonical quartet. Start at (sa, sa).
            for (std::size_t ket = bra - (sb - sa); ket < ngp; ++ket)
            {
                if (qmax[bra] * qmax[ket] < tol_eri)
                    continue;
                const std::size_t sc = group_pairs[ket].a;
                const std::size_t sd = group_pairs[ket].b;
                const RysShellGroup &gC = groups[sc];
                const RysShellGroup &gD = groups[sd];

                const int L_AB = group_L[sa] + group_L[sb];
                const int L_CD = group_L[sc] + group_L[sd];
                const HartreeFock::IntegralMethod quartet_engine = _auto_engine(L_AB, L_CD);
                const bool quartet_uses_hgp =
                    quartet_engine == HartreeFock::IntegralMethod::HeadGordonPople;
                const bool quartet_uses_rys =
                    quartet_engine == HartreeFock::IntegralMethod::RysQuadrature;

                const std::size_t nCq = gC.n_components;
                const std::size_t nDq = gD.n_components;
                const std::size_t nCDq = nCq * nDq;
                // -1: unasked, 1: AutoBlockKernel prepared, 0: declined (use fallback)
                int block_state = -1;
                bool hoist_block_ready = false;
                auto ensure_hoist_block = [&]()
                {
                    if (hoist_block_ready)
                        return;
                    hoist_block.assign(
                        gA.n_components * gB.n_components * nCDq, 0.0);
                    const HartreeFock::ContractedView *const *vA =
                        ao_views.data() + gA.first_ao;
                    const HartreeFock::ContractedView *const *vB =
                        ao_views.data() + gB.first_ao;
                    const HartreeFock::ContractedView *const *vC =
                        ao_views.data() + gC.first_ao;
                    const HartreeFock::ContractedView *const *vD =
                        ao_views.data() + gD.first_ao;
                    if (quartet_uses_rys)
                        HartreeFock::RysQuad::_contracted_eri_block_hoisted_views(
                            vA, gA.n_components, vB, gB.n_components,
                            vC, nCq, vD, nDq, kernel, omega, hoist_block.data());
                    else
                        HartreeFock::HeadGordonPople::_contracted_eri_block_hoisted_views(
                            vA, gA.n_components, vB, gB.n_components,
                            vC, nCq, vD, nDq, kernel, omega, hoist_block.data());
                    hoist_block_ready = true;
                };

                for (std::size_t ca = 0; ca < gA.n_components; ++ca)
                {
                    const HartreeFock::ContractedView &cvA = *ao_views[gA.first_ao + ca];
                    const std::size_t i = cvA._index;
                    const int lAx = cvA._cartesian[0], lAy = cvA._cartesian[1], lAz = cvA._cartesian[2];

                    for (std::size_t cb = 0; cb < gB.n_components; ++cb)
                    {
                        const HartreeFock::ContractedView &cvB = *ao_views[gB.first_ao + cb];
                        const std::size_t j = cvB._index;
                        if (j < i) // bra upper triangle: j >= i
                            continue;
                        const int lBx = cvB._cartesian[0], lBy = cvB._cartesian[1], lBz = cvB._cartesian[2];

                        for (std::size_t cc = 0; cc < gC.n_components; ++cc)
                        {
                            const HartreeFock::ContractedView &cvC = *ao_views[gC.first_ao + cc];
                            const std::size_t k = cvC._index;
                            const int lCx = cvC._cartesian[0], lCy = cvC._cartesian[1], lCz = cvC._cartesian[2];

                            for (std::size_t cd = 0; cd < gD.n_components; ++cd)
                            {
                                const HartreeFock::ContractedView &cvD = *ao_views[gD.first_ao + cd];
                                const std::size_t l = cvD._index;
                                if (l < k) // ket upper triangle: l >= k
                                    continue;
                                // bra-ket canonical: (k,l) >=_lex (i,j)
                                if (k < i || (k == i && l < j))
                                    continue;

                                const int lDx = cvD._cartesian[0], lDy = cvD._cartesian[1], lDz = cvD._cartesian[2];

                                if (Q[i * nb + j] * Q[k * nb + l] < tol_eri)
                                    continue;

                                std::vector<QuartetOrbitElem> orbit;
                                if (use_sym)
                                {
                                    auto [orb, forced_zero] =
                                        build_quartet_orbit(i, j, k, l, *sym_ops);
                                    if (forced_zero)
                                        continue;
                                    orbit = std::move(orb);
                                    if (orbit.front().i != i || orbit.front().j != j ||
                                        orbit.front().k != k || orbit.front().l != l)
                                        continue;
                                }

                                if (block_state < 0)
                                {
                                    const HartreeFock::ShellPair *sp_ab0 =
                                        pair_of[gA.first_ao * nb + gB.first_ao];
                                    const HartreeFock::ShellPair *sp_cd0 =
                                        pair_of[gC.first_ao * nb + gD.first_ao];
                                    if (sp_ab0 && sp_cd0)
                                    {
                                        request.ab = sp_ab0;
                                        request.cd = sp_cd0;
                                        request.L[0] = group_L[sa]; request.L[1] = group_L[sb];
                                        request.L[2] = group_L[sc]; request.L[3] = group_L[sd];
                                        request.views[0] = ao_views.data() + gA.first_ao;
                                        request.views[1] = ao_views.data() + gB.first_ao;
                                        request.views[2] = ao_views.data() + gC.first_ao;
                                        request.views[3] = ao_views.data() + gD.first_ao;
                                        request.n[0] = gA.n_components; request.n[1] = gB.n_components;
                                        request.n[2] = gC.n_components; request.n[3] = gD.n_components;
                                        block_state = block.prepare(request) ? 1 : 0;
                                    }
                                    else
                                    {
                                        block_state = 0;
                                    }
                                }

                                double val;
                                if (block_state == 1)
                                {
                                    val = block.value(ca, cb, cc, cd);
                                }
                                else if (quartet_uses_hgp || quartet_uses_rys)
                                {
                                    ensure_hoist_block();
                                    val = hoist_block[((ca * gB.n_components + cb) * nCq + cc) * nDq + cd];
                                }
                                else
                                {
                                    const HartreeFock::ShellPair &spAB = *pair_of[i * nb + j];
                                    const HartreeFock::ShellPair &spCD = *pair_of[k * nb + l];
                                    val = _auto_contracted_eri(
                                        spAB, spCD,
                                        lAx, lAy, lAz, lBx, lBy, lBz,
                                        lCx, lCy, lCz, lDx, lDy, lDz,
                                        kernel, omega);
                                }

                                if (!use_sym)
                                {
                                    write_eri_permutations(eri, nb, nb2, nb3, i, j, k, l, val);
                                    continue;
                                }

                                for (const auto &elem : orbit)
                                    write_eri_permutations(
                                        eri, nb, nb2, nb3,
                                        elem.i, elem.j, elem.k, elem.l,
                                        static_cast<double>(elem.sign) * val);
                            }
                        }
                    }
                }
            }
        }
    }

    HartreeFock::Mpi::allreduce_inplace(eri.data(), eri.size());
    return eri;
}

// ─── Public: spherical ERI tensor without the Cartesian one ───────────────────

std::expected<std::vector<double>, std::string> HartreeFock::RysQuad::_compute_2e_spherical(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis_cart,
    const Eigen::MatrixXd &cart_to_sph,
    const HartreeFock::IntegralMethod engine,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri)
{
    const std::size_t nc = nbasis_cart;
    const std::size_t ns = static_cast<std::size_t>(cart_to_sph.rows());
    if (static_cast<std::size_t>(cart_to_sph.cols()) != nc)
        return std::unexpected("_compute_2e_spherical: cart_to_sph.cols() does not match nbasis_cart");

    std::vector<const HartreeFock::ContractedView *> ao_views;
    const std::vector<RysShellGroup> groups = shell_groups_from_pairs(shell_pairs, nc, ao_views);
    const std::size_t ngroups = groups.size();

    // Each shell's block of C: its Cartesian columns map to a contiguous run of
    // spherical rows, in shell order. Check that, and that C has no entry
    // outside these blocks, rather than assume it.
    struct SphShell
    {
        std::size_t first = 0;
        std::size_t n = 0;
        bool is_identity = false;
        Eigen::MatrixXd T; // n × n_components
    };
    std::vector<SphShell> sph(ngroups);
    std::size_t next_row = 0;
    Eigen::Index nnz_blocks = 0;
    for (std::size_t g = 0; g < ngroups; ++g)
    {
        const auto c0 = static_cast<Eigen::Index>(groups[g].first_ao);
        const auto ncg = static_cast<Eigen::Index>(groups[g].n_components);
        std::size_t n_rows = 0;
        for (std::size_t r = next_row; r < ns; ++r)
        {
            if ((cart_to_sph.row(static_cast<Eigen::Index>(r)).segment(c0, ncg).array() != 0.0).any())
                ++n_rows;
            else
                break;
        }
        if (n_rows == 0)
            return std::unexpected("_compute_2e_spherical: a shell has no spherical rows at the expected position");
        sph[g].first = next_row;
        sph[g].n = n_rows;
        sph[g].T = cart_to_sph.block(static_cast<Eigen::Index>(next_row), c0,
                                     static_cast<Eigen::Index>(n_rows), ncg);
        sph[g].is_identity =
            (static_cast<Eigen::Index>(n_rows) == ncg) &&
            (sph[g].T - Eigen::MatrixXd::Identity(ncg, ncg)).cwiseAbs().maxCoeff() == 0.0;
        nnz_blocks += (sph[g].T.array() != 0.0).count();
        next_row += n_rows;
    }
    if (next_row != ns || nnz_blocks != (cart_to_sph.array() != 0.0).count())
        return std::unexpected("_compute_2e_spherical: cart_to_sph is not block-diagonal by shell");

    // Same per-component Schwarz screen as the Cartesian builds, plus each
    // shell pair's maximum so a fully screened quartet is skipped whole.
    const std::vector<double> Q = HartreeFock::Screening::schwarz_table_hgp(shell_pairs, nc, nullptr);

    struct GroupPair
    {
        std::size_t a;
        std::size_t b;
        double q_max;
    };
    std::vector<GroupPair> group_pairs;
    group_pairs.reserve(ngroups * (ngroups + 1) / 2);
    for (std::size_t sa = 0; sa < ngroups; ++sa)
        for (std::size_t sb = sa; sb < ngroups; ++sb)
        {
            double q_max = 0.0;
            for (std::size_t ca = 0; ca < groups[sa].n_components; ++ca)
                for (std::size_t cb = 0; cb < groups[sb].n_components; ++cb)
                    q_max = std::max(q_max, Q[(groups[sa].first_ao + ca) * nc + groups[sb].first_ao + cb]);
            group_pairs.push_back({sa, sb, q_max});
        }
    const std::size_t ngp = group_pairs.size();

    std::vector<double> eri(ns * ns * ns * ns, 0.0);
    const std::size_t ns2 = ns * ns, ns3 = ns2 * ns;

    std::vector<const HartreeFock::ShellPair *> pair_of(nc * nc, nullptr);
    for (const auto &sp : shell_pairs)
    {
        const std::size_t ia = sp.A._index;
        const std::size_t ib = sp.B._index;
        pair_of[ia * nc + ib] = &sp;
        pair_of[ib * nc + ia] = &sp;
    }
    std::vector<int> group_L(ngroups, 0);
    std::vector<double> norm_ratio(nc, 1.0);
    for (std::size_t g = 0; g < ngroups; ++g)
    {
        const HartreeFock::ContractedView &first = *ao_views[groups[g].first_ao];
        const auto &c = first._cartesian;
        group_L[g] = c[0] + c[1] + c[2];
        for (std::size_t comp = 0; comp < groups[g].n_components; ++comp)
            norm_ratio[groups[g].first_ao + comp] =
                ao_views[groups[g].first_ao + comp]->_component_norm / first._component_norm;
    }

    // MPI: each rank takes every size-th bra shell pair; the allreduce(SUM)
    // after the loop merges the disjoint canonical sets. Same scheme as the
    // Cartesian builds.
    const int mpi_rank = HartreeFock::Mpi::rank();
    const int mpi_size = HartreeFock::Mpi::size();

#pragma omp parallel
    {
        auto block = HartreeFock::Integrals::auto_block_kernel();
        HartreeFock::Integrals::BlockEriRequest request;
        request.norm_ratio = norm_ratio.data();
        request.kernel = kernel;
        request.omega = omega;
        std::vector<double> cart, t1, t2;

#pragma omp for schedule(dynamic, 8)
        for (std::size_t bra = 0; bra < ngp; ++bra)
        {
            if (mpi_size > 1 &&
                static_cast<int>(bra % static_cast<std::size_t>(mpi_size)) != mpi_rank)
                continue;
            const std::size_t sa = group_pairs[bra].a, sb = group_pairs[bra].b;
            const RysShellGroup &gA = groups[sa];
            const RysShellGroup &gB = groups[sb];
            const std::size_t nA = gA.n_components, nB = gB.n_components;

            // A canonical element (i <= j, k <= l, (i,j) <=_lex (k,l)) has
            // shell(k) >= shell(i), but when shell(k) == shell(i) the ket shell
            // pair can precede the bra pair (e.g. (P1 P2 | P1 P1) holds
            // (3,6|4,4)). So start at the first pair (sa, sa) and let the
            // element filter below pick the canonical ones: each element has
            // exactly one owning quartet.
            for (std::size_t ket = bra - (sb - sa); ket < ngp; ++ket)
            {
                if (group_pairs[bra].q_max * group_pairs[ket].q_max < tol_eri)
                    continue;
                const std::size_t sc = group_pairs[ket].a, sd = group_pairs[ket].b;
                const RysShellGroup &gC = groups[sc];
                const RysShellGroup &gD = groups[sd];
                const std::size_t nC = gC.n_components, nD = gD.n_components;
                const HartreeFock::ContractedView *const *vA = ao_views.data() + gA.first_ao;
                const HartreeFock::ContractedView *const *vB = ao_views.data() + gB.first_ao;
                const HartreeFock::ContractedView *const *vC = ao_views.data() + gC.first_ao;
                const HartreeFock::ContractedView *const *vD = ao_views.data() + gD.first_ao;

                // ── Cartesian block [a][b][c][d], routed via AutoBlockKernel when Auto ──
                cart.assign(nA * nB * nC * nD, 0.0);
                bool used_block = false;
                if (engine == HartreeFock::IntegralMethod::Auto)
                {
                    const HartreeFock::ShellPair *sp_ab0 = pair_of[gA.first_ao * nc + gB.first_ao];
                    const HartreeFock::ShellPair *sp_cd0 = pair_of[gC.first_ao * nc + gD.first_ao];
                    if (sp_ab0 && sp_cd0)
                    {
                        request.ab = sp_ab0;
                        request.cd = sp_cd0;
                        request.L[0] = group_L[sa]; request.L[1] = group_L[sb];
                        request.L[2] = group_L[sc]; request.L[3] = group_L[sd];
                        request.views[0] = vA; request.views[1] = vB;
                        request.views[2] = vC; request.views[3] = vD;
                        request.n[0] = nA; request.n[1] = nB;
                        request.n[2] = nC; request.n[3] = nD;
                        if (block.prepare(request))
                        {
                            used_block = true;
                            std::size_t idx = 0;
                            for (std::size_t a = 0; a < nA; ++a)
                                for (std::size_t b = 0; b < nB; ++b)
                                {
                                    const double qab = Q[(gA.first_ao + a) * nc + gB.first_ao + b];
                                    for (std::size_t c = 0; c < nC; ++c)
                                        for (std::size_t d = 0; d < nD; ++d, ++idx)
                                            if (qab * Q[(gC.first_ao + c) * nc + gD.first_ao + d] >= tol_eri)
                                                cart[idx] = block.value(a, b, c, d);
                                }
                        }
                    }
                }
                if (!used_block)
                {
                    HartreeFock::IntegralMethod quartet_engine = engine;
                    if (engine == HartreeFock::IntegralMethod::Auto)
                        quartet_engine = _auto_engine(group_L[sa] + group_L[sb],
                                                      group_L[sc] + group_L[sd]);
                    if (quartet_engine == HartreeFock::IntegralMethod::HeadGordonPople)
                        HartreeFock::HeadGordonPople::_contracted_eri_block_hoisted_views(
                            vA, nA, vB, nB, vC, nC, vD, nD, kernel, omega, cart.data());
                    else if (quartet_engine == HartreeFock::IntegralMethod::RysQuadrature)
                        HartreeFock::RysQuad::_contracted_eri_block_hoisted_views(
                            vA, nA, vB, nB, vC, nC, vD, nD, kernel, omega, cart.data());
                    else
                    {
                        std::size_t idx = 0;
                        for (std::size_t a = 0; a < nA; ++a)
                            for (std::size_t b = 0; b < nB; ++b)
                            {
                                const std::size_t ia = vA[a]->_index, ib = vB[b]->_index;
                                const HartreeFock::ShellPair *spAB_ptr = pair_of[ia * nc + ib];
                                std::optional<HartreeFock::ShellPair> spAB_own;
                                if (!spAB_ptr)
                                    spAB_ptr = &spAB_own.emplace(*vA[a], *vB[b]);
                                const HartreeFock::ShellPair &spAB = *spAB_ptr;
                                for (std::size_t c = 0; c < nC; ++c)
                                    for (std::size_t d = 0; d < nD; ++d, ++idx)
                                    {
                                        const std::size_t ic = vC[c]->_index, id = vD[d]->_index;
                                        const HartreeFock::ShellPair *spCD_ptr = pair_of[ic * nc + id];
                                        std::optional<HartreeFock::ShellPair> spCD_own;
                                        if (!spCD_ptr)
                                            spCD_ptr = &spCD_own.emplace(*vC[c], *vD[d]);
                                        const HartreeFock::ShellPair &spCD = *spCD_ptr;
                                        const int *lA = vA[a]->_cartesian.data(), *lB = vB[b]->_cartesian.data();
                                        const int *lC = vC[c]->_cartesian.data(), *lD = vD[d]->_cartesian.data();
                                        cart[idx] = HartreeFock::ObaraSaika::_contracted_eri_elem(
                                            spAB, spCD, lA[0], lA[1], lA[2], lB[0], lB[1], lB[2],
                                            lC[0], lC[1], lC[2], lD[0], lD[1], lD[2], kernel, omega);
                                    }
                            }
                    }
                    // Per-component screen, as the Cartesian tensor applies it.
                    std::size_t idx = 0;
                    for (std::size_t a = 0; a < nA; ++a)
                        for (std::size_t b = 0; b < nB; ++b)
                        {
                            const double qab = Q[(gA.first_ao + a) * nc + gB.first_ao + b];
                            for (std::size_t c = 0; c < nC; ++c)
                                for (std::size_t d = 0; d < nD; ++d, ++idx)
                                    if (qab * Q[(gC.first_ao + c) * nc + gD.first_ao + d] < tol_eri)
                                        cart[idx] = 0.0;
                        }
                }

                // ── Four one-index transforms with the shells' C blocks (skipping s/p identities) ──
                const SphShell &pA = sph[sa], &pB = sph[sb], &pC = sph[sc], &pD = sph[sd];
                const std::size_t mA = pA.n, mB = pB.n, mC = pC.n, mD = pD.n;
                // d -> s: s1[a][b][c][s]
                const double *s1 = cart.data();
                if (!pD.is_identity)
                {
                    t1.assign(nA * nB * nC * mD, 0.0);
                    for (std::size_t abc = 0; abc < nA * nB * nC; ++abc)
                        for (std::size_t s = 0; s < mD; ++s)
                        {
                            double acc = 0.0;
                            for (std::size_t d = 0; d < nD; ++d)
                                acc += pD.T(s, d) * cart[abc * nD + d];
                            t1[abc * mD + s] = acc;
                        }
                    s1 = t1.data();
                }
                // c -> r: s2[a][b][r][s]
                const double *s2 = s1;
                if (!pC.is_identity)
                {
                    t2.assign(nA * nB * mC * mD, 0.0);
                    for (std::size_t ab = 0; ab < nA * nB; ++ab)
                        for (std::size_t r = 0; r < mC; ++r)
                            for (std::size_t c = 0; c < nC; ++c)
                            {
                                const double t = pC.T(r, c);
                                if (t == 0.0)
                                    continue;
                                for (std::size_t s = 0; s < mD; ++s)
                                    t2[(ab * mC + r) * mD + s] += t * s1[(ab * nC + c) * mD + s];
                            }
                    s2 = t2.data();
                }
                // b -> q: s3[a][q][r][s]
                const std::size_t mCD = mC * mD;
                const double *s3 = s2;
                if (!pB.is_identity)
                {
                    // Note: s2 may alias t1 if pD was non-identity and pC was identity;
                    // use the buffer that s2 does not point to.
                    std::vector<double> &dst = (s2 == t1.data()) ? t2 : t1;
                    dst.assign(nA * mB * mCD, 0.0);
                    for (std::size_t a = 0; a < nA; ++a)
                        for (std::size_t q = 0; q < mB; ++q)
                            for (std::size_t b = 0; b < nB; ++b)
                            {
                                const double t = pB.T(q, b);
                                if (t == 0.0)
                                    continue;
                                for (std::size_t rs = 0; rs < mCD; ++rs)
                                    dst[(a * mB + q) * mCD + rs] += t * s2[(a * nB + b) * mCD + rs];
                            }
                    s3 = dst.data();
                }
                // a -> p, scattered as it is formed: only canonical elements
                // (q >= p, s >= r, (r,s) >=_lex (p,q)), each with its 8
                // permutations, so the tensor is exactly symmetric. Distinct
                // canonical shell quartets own disjoint elements, so plain
                // stores do not race.
                for (std::size_t p = 0; p < mA; ++p)
                    for (std::size_t q = 0; q < mB; ++q)
                    {
                        const std::size_t i = pA.first + p, j = pB.first + q;
                        if (j < i)
                            continue;
                        for (std::size_t r = 0; r < mC; ++r)
                            for (std::size_t s = 0; s < mD; ++s)
                            {
                                const std::size_t k = pC.first + r, l = pD.first + s;
                                if (l < k || k < i || (k == i && l < j))
                                    continue;
                                double val = 0.0;
                                if (pA.is_identity)
                                {
                                    val = s3[(p * mB + q) * mCD + r * mD + s];
                                }
                                else
                                {
                                    for (std::size_t a = 0; a < nA; ++a)
                                        val += pA.T(p, a) * s3[(a * mB + q) * mCD + r * mD + s];
                                }
                                eri[i * ns3 + j * ns2 + k * ns + l] = val;
                                eri[j * ns3 + i * ns2 + k * ns + l] = val;
                                eri[i * ns3 + j * ns2 + l * ns + k] = val;
                                eri[j * ns3 + i * ns2 + l * ns + k] = val;
                                eri[k * ns3 + l * ns2 + i * ns + j] = val;
                                eri[l * ns3 + k * ns2 + i * ns + j] = val;
                                eri[k * ns3 + l * ns2 + j * ns + i] = val;
                                eri[l * ns3 + k * ns2 + j * ns + i] = val;
                            }
                    }
            }
        }
    }

    HartreeFock::Mpi::allreduce_inplace(eri.data(), eri.size());
    return eri;
}

// ─── Public: RHF 2e Fock (direct SCF) ────────────────────────────────────────

Eigen::MatrixXd HartreeFock::RysQuad::_compute_2e_fock(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    const std::size_t nb = nbasis;
    const std::size_t nb2 = nb * nb;
    const std::size_t nb3 = nb * nb * nb;

    std::vector<double> eri = _compute_2e(shell_pairs, nbasis, kernel, omega, tol_eri, sym_ops);

    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(nb, nb);

#pragma omp parallel for schedule(static)
    for (std::size_t mu = 0; mu < nb; ++mu)
        for (std::size_t nu = 0; nu < nb; ++nu)
            for (std::size_t lam = 0; lam < nb; ++lam)
                for (std::size_t sig = 0; sig < nb; ++sig)
                    G(mu, nu) += density(lam, sig) *
                                 (eri[mu * nb3 + nu * nb2 + lam * nb + sig] - 0.5 * eri[mu * nb3 + lam * nb2 + nu * nb + sig]);

    return G;
}

// ─── Public: UHF 2e Fock (direct SCF) ────────────────────────────────────────

std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
HartreeFock::RysQuad::_compute_2e_fock_uhf(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &Pa,
    const Eigen::MatrixXd &Pb,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    const std::size_t nb = nbasis;
    const std::size_t nb2 = nb * nb;
    const std::size_t nb3 = nb * nb * nb;

    const Eigen::MatrixXd Pt = Pa + Pb;
    std::vector<double> eri = _compute_2e(shell_pairs, nbasis, kernel, omega, tol_eri, sym_ops);

    Eigen::MatrixXd Ga = Eigen::MatrixXd::Zero(nb, nb);
    Eigen::MatrixXd Gb = Eigen::MatrixXd::Zero(nb, nb);

#pragma omp parallel for schedule(static)
    for (std::size_t mu = 0; mu < nb; ++mu)
        for (std::size_t nu = 0; nu < nb; ++nu)
            for (std::size_t lam = 0; lam < nb; ++lam)
                for (std::size_t sig = 0; sig < nb; ++sig)
                {
                    const double coulomb = eri[mu * nb3 + nu * nb2 + lam * nb + sig];
                    const double exch = eri[mu * nb3 + lam * nb2 + nu * nb + sig];
                    Ga(mu, nu) += Pt(lam, sig) * coulomb - Pa(lam, sig) * exch;
                    Gb(mu, nu) += Pt(lam, sig) * coulomb - Pb(lam, sig) * exch;
                }

    return {Ga, Gb};
}

// ─── Auto-dispatch variants ───────────────────────────────────────────────────
//
// Per-quartet three-way engine selection (see `_auto_engine` above). OS, HGP
// and Rys are all reachable from the auto path. The Fock-auto entries reuse
// `_compute_2e_auto` so they pick up the same per-quartet dispatch.

Eigen::MatrixXd HartreeFock::RysQuad::_compute_2e_fock_auto(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    const std::size_t nb = nbasis;
    const std::size_t nb2 = nb * nb;
    const std::size_t nb3 = nb * nb * nb;
    std::vector<double> eri = _compute_2e_auto(shell_pairs, nbasis, kernel, omega, tol_eri, sym_ops);
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(nb, nb);

#pragma omp parallel for schedule(static)
    for (std::size_t mu = 0; mu < nb; ++mu)
        for (std::size_t nu = 0; nu < nb; ++nu)
            for (std::size_t lam = 0; lam < nb; ++lam)
                for (std::size_t sig = 0; sig < nb; ++sig)
                    G(mu, nu) += density(lam, sig) *
                                 (eri[mu * nb3 + nu * nb2 + lam * nb + sig] - 0.5 * eri[mu * nb3 + lam * nb2 + nu * nb + sig]);
    return G;
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
HartreeFock::RysQuad::_compute_2e_fock_uhf_auto(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &Pa,
    const Eigen::MatrixXd &Pb,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    const std::size_t nb = nbasis;
    const std::size_t nb2 = nb * nb;
    const std::size_t nb3 = nb * nb * nb;
    const Eigen::MatrixXd Pt = Pa + Pb;
    std::vector<double> eri = _compute_2e_auto(shell_pairs, nbasis, kernel, omega, tol_eri, sym_ops);
    Eigen::MatrixXd Ga = Eigen::MatrixXd::Zero(nb, nb);
    Eigen::MatrixXd Gb = Eigen::MatrixXd::Zero(nb, nb);

#pragma omp parallel for schedule(static)
    for (std::size_t mu = 0; mu < nb; ++mu)
        for (std::size_t nu = 0; nu < nb; ++nu)
            for (std::size_t lam = 0; lam < nb; ++lam)
                for (std::size_t sig = 0; sig < nb; ++sig)
                {
                    const double coulomb = eri[mu * nb3 + nu * nb2 + lam * nb + sig];
                    const double exch = eri[mu * nb3 + lam * nb2 + nu * nb + sig];
                    Ga(mu, nu) += Pt(lam, sig) * coulomb - Pa(lam, sig) * exch;
                    Gb(mu, nu) += Pt(lam, sig) * coulomb - Pb(lam, sig) * exch;
                }
    return {Ga, Gb};
}

// ─── Memory-direct Fock builders (no nb^4 tensor) ────────────────────────────
//
// Same results as the two-phase builders above, driven by the shared fused loop
// (fused_fock.h). Each canonical quartet is contracted straight into G; the nb^4
// tensor is never allocated. Only the per-quartet ERI callable differs between
// engines -- here the Rys kernel, and for the Auto entries the same
// angular-momentum dispatch (_auto_contracted_eri) the Auto tensor path uses.
//
// sym_ops delegates to the two-phase builder -- see the note in fused_fock.h.

namespace
{
    inline Eigen::MatrixXd rys_schwarz_matrix(
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::size_t nb,
        const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
    {
        const std::vector<double> flat =
            HartreeFock::Screening::schwarz_table_hgp(shell_pairs, nb, sym_ops);
        Eigen::MatrixXd Q(nb, nb);
        for (std::size_t i = 0; i < nb; ++i)
            for (std::size_t j = 0; j < nb; ++j)
                Q(i, j) = flat[i * nb + j];
        return Q;
    }

    constexpr auto rys_eri_elem =
        [](const HartreeFock::ShellPair &spAB, const HartreeFock::ShellPair &spCD,
           int lAx, int lAy, int lAz, int lBx, int lBy, int lBz,
           int lCx, int lCy, int lCz, int lDx, int lDy, int lDz,
           HartreeFock::ERIKernel k, double w)
    {
        return HartreeFock::RysQuad::_rys_contracted_eri(
            spAB, spCD, lAx, lAy, lAz, lBx, lBy, lBz,
            lCx, lCy, lCz, lDx, lDy, lDz, k, w);
    };

    constexpr auto auto_eri_elem =
        [](const HartreeFock::ShellPair &spAB, const HartreeFock::ShellPair &spCD,
           int lAx, int lAy, int lAz, int lBx, int lBy, int lBz,
           int lCx, int lCy, int lCz, int lDx, int lDy, int lDz,
           HartreeFock::ERIKernel k, double w)
    {
        return _auto_contracted_eri(
            spAB, spCD, lAx, lAy, lAz, lBx, lBy, lBz,
            lCx, lCy, lCz, lDx, lDy, lDz, k, w);
    };

    // The Auto engine's block kernels: auto_block_eri.h.
    using HartreeFock::Integrals::auto_block_kernel;

    // One body for all four entries; `elem` picks Rys or Auto.
    template <typename Elem, typename Block = HartreeFock::Integrals::NoBlockKernel>
    Eigen::MatrixXd rys_fused_rhf(
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const Eigen::MatrixXd &density, std::size_t nb,
        HartreeFock::ERIKernel kernel, double omega, double tol_eri,
        const std::vector<HartreeFock::SignedAOSymOp> *sym_ops, Elem elem,
        HartreeFock::Integrals::FusedTerm term, Block block = {}, bool density_screen = true)
    {
        const Eigen::MatrixXd Q = rys_schwarz_matrix(shell_pairs, nb, sym_ops);
        Eigen::MatrixXd G, Ga_unused, Gb_unused;
        HartreeFock::Integrals::FusedFockDensities dens;
        dens.P = &density;
        HartreeFock::Integrals::fused_fock_build(
            shell_pairs, nb, Q, kernel, omega, tol_eri,
            /*spin_resolved=*/false, dens, G, Ga_unused, Gb_unused, elem, sym_ops, term,
            block, true, density_screen);
        return G;
    }

    template <typename Elem, typename Block = HartreeFock::Integrals::NoBlockKernel>
    std::vector<Eigen::MatrixXd> rys_fused_batch(
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::span<const HartreeFock::Integrals::FockChannel> channels, std::size_t nb,
        HartreeFock::ERIKernel kernel, double omega, double tol_eri,
        const std::vector<HartreeFock::SignedAOSymOp> *sym_ops, Elem elem,
        Block block = {}, bool density_screen = true)
    {
        const Eigen::MatrixXd Q = rys_schwarz_matrix(shell_pairs, nb, sym_ops);
        Eigen::MatrixXd unused;
        std::vector<Eigen::MatrixXd> out;
        HartreeFock::Integrals::FusedFockDensities dens;
        dens.channels = channels;
        HartreeFock::Integrals::fused_fock_build(
            shell_pairs, nb, Q, kernel, omega, tol_eri,
            /*spin_resolved=*/false, dens, unused, unused, unused, elem, sym_ops,
            HartreeFock::Integrals::FusedTerm::Combined, block, true, density_screen, &out);
        return out;
    }

    template <typename Elem, typename Block = HartreeFock::Integrals::NoBlockKernel>
    std::pair<Eigen::MatrixXd, Eigen::MatrixXd> rys_fused_raw_jk(
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const Eigen::MatrixXd &density, std::size_t nb,
        HartreeFock::ERIKernel kernel, double omega, double tol_eri,
        const std::vector<HartreeFock::SignedAOSymOp> *sym_ops, Elem elem,
        Block block = {})
    {
        const Eigen::MatrixXd Q = rys_schwarz_matrix(shell_pairs, nb, sym_ops);
        Eigen::MatrixXd J, K, unused;
        HartreeFock::Integrals::FusedFockDensities dens;
        dens.P = &density;
        HartreeFock::Integrals::fused_fock_build(
            shell_pairs, nb, Q, kernel, omega, tol_eri,
            /*spin_resolved=*/false, dens, J, K, unused, elem, sym_ops,
            HartreeFock::Integrals::FusedTerm::RawCoulombExchange, block);
        return {std::move(J), std::move(K)};
    }

    template <typename Elem, typename Block = HartreeFock::Integrals::NoBlockKernel>
    std::pair<Eigen::MatrixXd, Eigen::MatrixXd> rys_fused_uhf(
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const Eigen::MatrixXd &Pa, const Eigen::MatrixXd &Pb, std::size_t nb,
        HartreeFock::ERIKernel kernel, double omega, double tol_eri,
        const std::vector<HartreeFock::SignedAOSymOp> *sym_ops, Elem elem,
        HartreeFock::Integrals::FusedTerm term, Block block = {}, bool density_screen = true)
    {
        const Eigen::MatrixXd Q = rys_schwarz_matrix(shell_pairs, nb, sym_ops);
        const Eigen::MatrixXd Pt = Pa + Pb;
        Eigen::MatrixXd G_unused, Ga, Gb;
        HartreeFock::Integrals::FusedFockDensities dens;
        dens.Pt = &Pt;
        dens.Pa = &Pa;
        dens.Pb = &Pb;
        HartreeFock::Integrals::fused_fock_build(
            shell_pairs, nb, Q, kernel, omega, tol_eri,
            /*spin_resolved=*/true, dens, G_unused, Ga, Gb, elem, sym_ops, term,
            block, true, density_screen);
        return {Ga, Gb};
    }
}

Eigen::MatrixXd HartreeFock::RysQuad::_compute_2e_fock_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density, const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel, const double omega, const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops,
    HartreeFock::Integrals::FusedTerm term,
    bool density_screen)
{
    return rys_fused_rhf(shell_pairs, density, nbasis, kernel, omega, tol_eri, sym_ops, rys_eri_elem, term, {}, density_screen);
}

std::vector<Eigen::MatrixXd> HartreeFock::RysQuad::_compute_2e_fock_batch_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    std::span<const HartreeFock::Integrals::FockChannel> channels,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops,
    bool density_screen)
{
    return rys_fused_batch(shell_pairs, channels, nbasis, kernel, omega, tol_eri, sym_ops, rys_eri_elem, {},
                           density_screen);
}

std::vector<Eigen::MatrixXd> HartreeFock::RysQuad::_compute_2e_fock_batch_auto_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    std::span<const HartreeFock::Integrals::FockChannel> channels,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops,
    bool density_screen)
{
    return rys_fused_batch(shell_pairs, channels, nbasis, kernel, omega, tol_eri, sym_ops, auto_eri_elem,
                           auto_block_kernel(), density_screen);
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
HartreeFock::RysQuad::_compute_2e_jk_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density, const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel, const double omega, const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    return rys_fused_raw_jk(shell_pairs, density, nbasis, kernel, omega, tol_eri,
        sym_ops, rys_eri_elem);
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
HartreeFock::RysQuad::_compute_2e_fock_uhf_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &Pa, const Eigen::MatrixXd &Pb, const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel, const double omega, const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops,
    HartreeFock::Integrals::FusedTerm term,
    bool density_screen)
{
    return rys_fused_uhf(shell_pairs, Pa, Pb, nbasis, kernel, omega, tol_eri, sym_ops, rys_eri_elem, term, {}, density_screen);
}

Eigen::MatrixXd HartreeFock::RysQuad::_compute_2e_fock_auto_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density, const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel, const double omega, const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops,
    HartreeFock::Integrals::FusedTerm term,
    bool density_screen)
{
    return rys_fused_rhf(shell_pairs, density, nbasis, kernel, omega, tol_eri, sym_ops, auto_eri_elem, term, auto_block_kernel(), density_screen);
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
HartreeFock::RysQuad::_compute_2e_jk_auto_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density, const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel, const double omega, const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    return rys_fused_raw_jk(shell_pairs, density, nbasis, kernel, omega, tol_eri,
        sym_ops, auto_eri_elem, auto_block_kernel());
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
HartreeFock::RysQuad::_compute_2e_fock_uhf_auto_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &Pa, const Eigen::MatrixXd &Pb, const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel, const double omega, const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops,
    HartreeFock::Integrals::FusedTerm term,
    bool density_screen)
{
    return rys_fused_uhf(shell_pairs, Pa, Pb, nbasis, kernel, omega, tol_eri, sym_ops, auto_eri_elem, term, auto_block_kernel(), density_screen);
}


void HartreeFock::RysQuad::release_thread_scratch() noexcept
{
    g_rys_scratch = RysScratch{};
}
