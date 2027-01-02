#include "os.h"
#include "base.h"
#include "boys.h"
#include "base/mpi_env.h"
#include "quartet_layout.h"
#include "fock_accumulate.h"
#include "fused_fock.h"
#include "auto_deriv_block_eri.h"
#include "hgp_deriv2_block_eri.h"

#ifdef USE_OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <span>
#include <cmath>
#include <cstdint>
#include <format>
#include <numbers>
#include <vector>

static Eigen::MatrixXd compute_external_charge_attraction_impl(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const std::vector<HartreeFock::ExternalCharge> &charges,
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

    // ─── Shell-quartet iteration support (H-10 step 2b) ──────────────────────
    //
    // _compute_2e receives the per-Cartesian-AO shell_pairs list, not the Basis,
    // so to iterate at shell-quartet granularity we reconstruct the shell
    // grouping from the pair list itself. build_shellpairs emits every diagonal
    // pair (i,i), so each AO i appears as some pair's A side with A._index == i;
    // collecting those recovers the full AO -> ContractedView table. Runs of
    // AOs sharing the same Shell* (contiguous by construction) form the groups.
    struct OsShellGroup
    {
        const HartreeFock::ContractedView *first = nullptr; // AO view of component 0
        std::size_t first_ao = 0;                           // _index of component 0
        std::size_t n_components = 0;                        // (L+1)(L+2)/2
    };

    static std::vector<OsShellGroup> shell_groups_from_pairs(
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::size_t nbasis,
        std::vector<const HartreeFock::ContractedView *> &ao_views)
    {
        // AO index -> its ContractedView, recovered from the diagonal pairs.
        ao_views.assign(nbasis, nullptr);
        for (const auto &sp : shell_pairs)
        {
            if (sp.A._index < nbasis)
                ao_views[sp.A._index] = &sp.A;
            if (sp.B._index < nbasis)
                ao_views[sp.B._index] = &sp.B;
        }

        std::vector<OsShellGroup> groups;
        const HartreeFock::Shell *current = nullptr;
        for (std::size_t ao = 0; ao < nbasis; ++ao)
        {
            const HartreeFock::ContractedView *view = ao_views[ao];
            const HartreeFock::Shell *shell = view ? view->_shell : nullptr;
            if (groups.empty() || shell != current)
            {
                OsShellGroup g;
                g.first = view;
                g.first_ao = ao;
                g.n_components = 1;
                groups.emplace_back(g);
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

    static void canonicalize_quartet(std::size_t &i, std::size_t &j,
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

    static bool append_pair_orbit(std::vector<PairOrbitElem> &orbit,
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

    static bool append_quartet_orbit(std::vector<QuartetOrbitElem> &orbit,
                                     std::size_t i, std::size_t j,
                                     std::size_t k, std::size_t l, int sign)
    {
        for (const auto &elem : orbit)
        {
            if (elem.i == i && elem.j == j && elem.k == k && elem.l == l)
                return elem.sign == sign;
        }
        orbit.push_back({i, j, k, l, sign});
        return true;
    }

    static std::pair<std::vector<PairOrbitElem>, bool> build_pair_orbit(
        std::size_t i, std::size_t j, const SymOps &sym_ops)
    {
        // Each AO symmetry operation maps one requested pair into an equivalent
        // representative. If the same canonical pair is reached with opposite
        // sign, the whole orbit cancels and the integral is symmetry-forbidden.
        std::vector<PairOrbitElem> orbit;
        orbit.reserve(sym_ops.size());

        for (const auto &op : sym_ops)
        {
            std::size_t ii = static_cast<std::size_t>(op.ao_map[i]);
            std::size_t jj = static_cast<std::size_t>(op.ao_map[j]);
            const int sign = static_cast<int>(op.ao_sign[i]) * static_cast<int>(op.ao_sign[j]);
            canonicalize_pair(ii, jj);
            if (!append_pair_orbit(orbit, ii, jj, sign))
                return {orbit, true};
        }

        std::sort(orbit.begin(), orbit.end(),
                  [](const PairOrbitElem &a, const PairOrbitElem &b)
                  {
                      return std::tie(a.i, a.j) < std::tie(b.i, b.j);
                  });
        return {orbit, false};
    }

    static std::pair<std::vector<QuartetOrbitElem>, bool> build_quartet_orbit(
        std::size_t i, std::size_t j, std::size_t k, std::size_t l,
        const SymOps &sym_ops)
    {
        // The four-index orbit plays the same role for ERIs: compute one
        // canonical quartet, then scatter the value across all symmetry-related
        // permutations with the accumulated AO sign.
        std::vector<QuartetOrbitElem> orbit;
        orbit.reserve(sym_ops.size());

        for (const auto &op : sym_ops)
        {
            std::size_t ii = static_cast<std::size_t>(op.ao_map[i]);
            std::size_t jj = static_cast<std::size_t>(op.ao_map[j]);
            std::size_t kk = static_cast<std::size_t>(op.ao_map[k]);
            std::size_t ll = static_cast<std::size_t>(op.ao_map[l]);
            const int sign = static_cast<int>(op.ao_sign[i]) * static_cast<int>(op.ao_sign[j]) *
                             static_cast<int>(op.ao_sign[k]) * static_cast<int>(op.ao_sign[l]);
            canonicalize_quartet(ii, jj, kk, ll);
            if (!append_quartet_orbit(orbit, ii, jj, kk, ll, sign))
                return {orbit, true};
        }

        std::sort(orbit.begin(), orbit.end(),
                  [](const QuartetOrbitElem &a, const QuartetOrbitElem &b)
                  {
                      return std::tie(a.i, a.j, a.k, a.l) < std::tie(b.i, b.j, b.k, b.l);
                  });
        return {orbit, false};
    }

    static void write_eri_permutations(std::vector<double> &eri,
                                       std::size_t nb, std::size_t nb2, std::size_t nb3,
                                       std::size_t i, std::size_t j,
                                       std::size_t k, std::size_t l,
                                       double val)
    {
        auto write_slot = [&](std::size_t idx)
        {
        // This scatter path is pure store-only symmetry replication: every
        // writer computes the same integral value for a given canonical slot.
        // We intentionally use `atomic write`, not `atomic update`, because
        // there is no read-modify-write reduction here.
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

    struct EriScratch
    {
        // Six-axis dims/strides/index shared with HGP and Rys (quartet_layout.h).
        HartreeFock::Integrals::SpatialQuartetLayout layout;
        int m_dim = 0;
        std::vector<double> vrr;
        std::vector<double> hrr;
        // Primitive-contracted (a0|c0) accumulator (OS-A4-1), mirroring HGP's
        // EriScratch::a0c0_accum. `_contracted_eri` sums each primitive pair's
        // (a0|c0) block here, then HRRs once per shell quartet instead of once
        // per primitive pair. Zeroed in resize_for_quartet.
        std::vector<double> a0c0_accum;
        std::size_t spatial_size = 0;
        double *vrr_data = nullptr;
        double *hrr_data = nullptr;
        double *a0c0_data = nullptr;

        void resize_for_quartet(
            int lABx, int lABy, int lABz,
            int lCDx, int lCDy, int lCDz,
            int mmax)
        {
            // Reuse one per-thread scratch object for the whole quartet so the
            // recurrence code can index dense contiguous buffers instead of
            // allocating nested vectors in the hot integral loops.
            m_dim = mmax + 1;
            const std::size_t spatial =
                layout.configure(lABx, lABy, lABz, lCDx, lCDy, lCDz);
            const std::size_t vrr_size = spatial * static_cast<std::size_t>(m_dim);
            // `_eri_vrr` overwrites every cell it later reads (the seed writes
            // (0,0,0,0,0,0,m), then each VRR step *assigns* before any read
            // pulls the new cell back). The HRR `h` buffer is fully overwritten
            // by the (ax,ay,az,cx,cy,cz)-loop extraction in `_os_eri_primitive`.
            // No zero-init is required for either buffer — skipping it removes
            // the largest memset hotspot in the ERI engine profile.
            if (vrr.size() < vrr_size)
                vrr.resize(vrr_size);
            if (hrr.size() < spatial)
                hrr.resize(spatial);
            spatial_size = spatial;
            // The (a0|c0) accumulator is summed into across primitive pairs, so
            // it must start zeroed for this quartet (unlike vrr/hrr, which are
            // fully overwritten before being read). Matches HGP's a0c0_accum.
            if (a0c0_accum.size() < spatial)
                a0c0_accum.resize(spatial);
            std::fill(a0c0_accum.begin(), a0c0_accum.begin() + spatial, 0.0);
            vrr_data = vrr.data();
            hrr_data = hrr.data();
            a0c0_data = a0c0_accum.data();
        }

        std::size_t spatial_index(
            int ax, int ay, int az,
            int cx, int cy, int cz) const
        {
            return layout.spatial_index(ax, ay, az, cx, cy, cz);
        }

        double &v(
            int ax, int ay, int az,
            int cx, int cy, int cz,
            int m)
        {
            return vrr_data[spatial_index(ax, ay, az, cx, cy, cz) *
                                static_cast<std::size_t>(m_dim) +
                            static_cast<std::size_t>(m)];
        }

        const double &v(
            int ax, int ay, int az,
            int cx, int cy, int cz,
            int m) const
        {
            return vrr_data[spatial_index(ax, ay, az, cx, cy, cz) *
                                static_cast<std::size_t>(m_dim) +
                            static_cast<std::size_t>(m)];
        }

        double &h(
            int ax, int ay, int az,
            int cx, int cy, int cz)
        {
            return hrr_data[spatial_index(ax, ay, az, cx, cy, cz)];
        }

        const double &h(
            int ax, int ay, int az,
            int cx, int cy, int cz) const
        {
            return hrr_data[spatial_index(ax, ay, az, cx, cy, cz)];
        }
    };

    static thread_local EriScratch _eri_scratch;

    struct ScreenedKernelData
    {
        double rho = 0.0;
        double prefactor_scale = 1.0;
        double boys_scale = 1.0;
    };

    static ScreenedKernelData screened_kernel_data(
        double rho,
        HartreeFock::ERIKernel kernel,
        double omega) noexcept
    {
        if (kernel == HartreeFock::ERIKernel::Coulomb)
            return ScreenedKernelData{.rho = rho, .prefactor_scale = 1.0, .boys_scale = 1.0};

        if (omega <= 0.0)
        {
            return kernel == HartreeFock::ERIKernel::LongRange
                       ? ScreenedKernelData{.rho = 0.0, .prefactor_scale = 0.0, .boys_scale = 0.0}
                       : ScreenedKernelData{.rho = rho, .prefactor_scale = 1.0, .boys_scale = 1.0};
        }

        const double omega2 = omega * omega;
        const double lambda = omega2 / (omega2 + rho);
        return ScreenedKernelData{
            .rho = lambda * rho,
            .prefactor_scale = std::sqrt(lambda),
            .boys_scale = lambda};
    }
} // namespace

inline double HartreeFock::ObaraSaika::_os_1d(const double gamma, const double distPA, const double distPB, const int lA, const int lB)
{
    // +2 shifted overlaps are needed by the kinetic energy formula (lB+2),
    // so the second dimension must accommodate lB = MAX_L + 2.
    double S[MAX_L + 3][MAX_L + 3] = {};

    S[0][0] = 1.0; // Set base factor

    // First build angular momentum in lA
    for (int i = 1; i <= lA; i++)
    {
        S[i][0] = distPA * S[i - 1][0];

        if (i > 1)
        {
            S[i][0] = (i - 1) * gamma * S[i - 2][0] + S[i][0];
        }
    }

    // Then build angular momentum in lA
    for (int j = 1; j <= lB; j++)
    {
        S[0][j] = distPB * S[0][j - 1];

        if (j > 1)
        {
            S[0][j] = (j - 1) * gamma * S[0][j - 2] + S[0][j];
        }
    }

    // Now build the full table
    for (int i = 1; i <= lA; i++)
    {
        for (int j = 1; j <= lB; j++)
        {
            S[i][j] = distPA * S[i - 1][j] +
                      j * gamma * S[i - 1][j - 1];

            if (i > 1)
                S[i][j] += (i - 1) * gamma * S[i - 2][j];
        }
    }

    return S[lA][lB];
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd> HartreeFock::ObaraSaika::_compute_1e(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    const std::size_t npairs = shell_pairs.size();
    Eigen::MatrixXd overlap = Eigen::MatrixXd::Zero(nbasis, nbasis);
    Eigen::MatrixXd kinetic = Eigen::MatrixXd::Zero(nbasis, nbasis);
    const bool use_sym = use_symmetry_ops(sym_ops);

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < npairs; i++)
    {
        const std::size_t ii = shell_pairs[i].A._index;
        const std::size_t jj = shell_pairs[i].B._index;
        std::vector<PairOrbitElem> orbit;

        if (use_sym)
        {
            auto [orb, forced_zero] = build_pair_orbit(ii, jj, *sym_ops);
            if (forced_zero)
                continue;
            orbit = std::move(orb);
            if (orbit.front().i != ii || orbit.front().j != jj)
                continue;
        }

        const auto [s, t] = _compute_3d_overlap_kinetic(shell_pairs[i]);

        if (!use_sym)
        {
            overlap(ii, jj) = s;
            overlap(jj, ii) = s;
            kinetic(ii, jj) = t;
            kinetic(jj, ii) = t;
            continue;
        }

        for (const auto &elem : orbit)
        {
            const double se = static_cast<double>(elem.sign) * s;
            const double te = static_cast<double>(elem.sign) * t;
            overlap(elem.i, elem.j) = se;
            overlap(elem.j, elem.i) = se;
            kinetic(elem.i, elem.j) = te;
            kinetic(elem.j, elem.i) = te;
        }
    }

    return {overlap, kinetic};
}

std::tuple<double, double> HartreeFock::ObaraSaika::_compute_3d_overlap_kinetic(const ShellPair &shell_pair)
{
    const auto &cartA = shell_pair.A._cartesian;
    const auto &cartB = shell_pair.B._cartesian;

    const auto &primitive_pairs = shell_pair.primitive_pairs;
    const std::size_t size_pp = primitive_pairs.size();

    double S = 0.0; // Overlap integral
    double T = 0.0; // Kinetic energy integral

    for (std::size_t i = 0; i < size_pp; i++)
    {
        const double half_inv_zeta = primitive_pairs[i].inv_zeta * 0.5;
        const double beta = primitive_pairs[i].beta;
        const double beta2 = beta * beta;
        const double scale = primitive_pairs[i].prefactor * primitive_pairs[i].coeff_product;

        // Base 1D overlaps S(lAx, lBx), S(lAy, lBy), S(lAz, lBz)
        const double Sx = _os_1d(half_inv_zeta, primitive_pairs[i].pA[0], primitive_pairs[i].pB[0], cartA[0], cartB[0]);
        const double Sy = _os_1d(half_inv_zeta, primitive_pairs[i].pA[1], primitive_pairs[i].pB[1], cartA[1], cartB[1]);
        const double Sz = _os_1d(half_inv_zeta, primitive_pairs[i].pA[2], primitive_pairs[i].pB[2], cartA[2], cartB[2]);

        S += Sx * Sy * Sz * scale;

        // Angular momenta on B
        const int lbx = cartB[0], lby = cartB[1], lbz = cartB[2];

        // +2 shifted overlaps: S(lA, lB+2)
        const double Sxp = _os_1d(half_inv_zeta, primitive_pairs[i].pA[0], primitive_pairs[i].pB[0], cartA[0], lbx + 2);
        const double Syp = _os_1d(half_inv_zeta, primitive_pairs[i].pA[1], primitive_pairs[i].pB[1], cartA[1], lby + 2);
        const double Szp = _os_1d(half_inv_zeta, primitive_pairs[i].pA[2], primitive_pairs[i].pB[2], cartA[2], lbz + 2);

        // -2 shifted overlaps: S(lA, lB-2) — only valid when lB >= 2
        const double Sxm = (lbx >= 2) ? _os_1d(half_inv_zeta, primitive_pairs[i].pA[0], primitive_pairs[i].pB[0], cartA[0], lbx - 2) : 0.0;
        const double Sym = (lby >= 2) ? _os_1d(half_inv_zeta, primitive_pairs[i].pA[1], primitive_pairs[i].pB[1], cartA[1], lby - 2) : 0.0;
        const double Szm = (lbz >= 2) ? _os_1d(half_inv_zeta, primitive_pairs[i].pA[2], primitive_pairs[i].pB[2], cartA[2], lbz - 2) : 0.0;

        // 1D kinetic contributions:
        // T_x(a,b) = -b*(b-1)/2 * S(a,b-2) + beta*(2b+1) * S(a,b) - 2*beta^2 * S(a,b+2)
        const double Tx = -0.5 * lbx * (lbx - 1) * Sxm + beta * (2 * lbx + 1) * Sx - 2.0 * beta2 * Sxp;
        const double Ty = -0.5 * lby * (lby - 1) * Sym + beta * (2 * lby + 1) * Sy - 2.0 * beta2 * Syp;
        const double Tz = -0.5 * lbz * (lbz - 1) * Szm + beta * (2 * lbz + 1) * Sz - 2.0 * beta2 * Szp;

        // T = Tx*Sy*Sz + Sx*Ty*Sz + Sx*Sy*Tz
        T += (Tx * Sy * Sz + Sx * Ty * Sz + Sx * Sy * Tz) * scale;
    }

    return {S, T};
}

// ─Nuclear attraction ─────────────

// Iterative HRR: transfer angular momentum from A-centre to B-centre.
// Recurrence: [a | b+1_q] = [a+1_q | b] + (A-B)_q * [a | b]
//
// Three sequential passes (z → y → x) each sweep the working array
// in ascending index order.  Because each update reads W[i+1] before
// writing W[i], W[i+1] is always the old (pre-pass) value — so the
// scan is safe in-place without an auxiliary buffer.
//
// Complexity: O(L^3 * (bx+by+bz))  vs  O(2^(bx+by+bz)) for the
// recursive version.
// VRR spatial dimension: each axis of the VRR table runs from 0 to
// lAx+lBx (or y,z equivalents). The fixed-size helpers below still use
// VRR_DIM-sized stack buffers where the footprint is modest, but the 4-center
// ERI scratch itself is allocated dynamically per quartet in `_eri_scratch`.
static constexpr int VRR_DIM = 2 * MAX_L + 1; // = 13; per-axis bound for compact stack helpers

static double _nuclear_hrr(
    const double V0[VRR_DIM][VRR_DIM][VRR_DIM],
    const int ax, const int ay, const int az,
    const int bx, const int by, const int bz,
    const double ABx, const double ABy, const double ABz)
{
    if (bx == 0 && by == 0 && bz == 0)
        return V0[ax][ay][az];

    // Working copy — same footprint as V0.
    double W[VRR_DIM][VRR_DIM][VRR_DIM];
    for (int ix = 0; ix <= ax + bx; ix++)
        for (int iy = 0; iy <= ay + by; iy++)
            for (int iz = 0; iz <= az + bz; iz++)
                W[ix][iy][iz] = V0[ix][iy][iz];

    // Phase 1 — transfer bz quanta to az.
    // After k steps: W[ix][iy][iz] = [ix, iy, iz | 0, 0, k]
    // for iz in [0, az + bz - k].
    for (int kz = 0; kz < bz; kz++)
        for (int ix = 0; ix <= ax + bx; ix++)
            for (int iy = 0; iy <= ay + by; iy++)
                for (int iz = 0; iz <= az + bz - kz - 1; iz++)
                    W[ix][iy][iz] = W[ix][iy][iz + 1] + ABz * W[ix][iy][iz];

    // Phase 2 — transfer by quanta to ay (iz range now [0, az]).
    // After k steps: W[ix][iy][iz] = [ix, iy, iz | 0, k, bz]
    // for iy in [0, ay + by - k].
    for (int ky = 0; ky < by; ky++)
        for (int ix = 0; ix <= ax + bx; ix++)
            for (int iy = 0; iy <= ay + by - ky - 1; iy++)
                for (int iz = 0; iz <= az; iz++)
                    W[ix][iy][iz] = W[ix][iy + 1][iz] + ABy * W[ix][iy][iz];

    // Phase 3 — transfer bx quanta to ax (iy range now [0, ay]).
    // After k steps: W[ix][iy][iz] = [ix, iy, iz | k, by, bz]
    // for ix in [0, ax + bx - k].
    for (int kx = 0; kx < bx; kx++)
        for (int ix = 0; ix <= ax + bx - kx - 1; ix++)
            for (int iy = 0; iy <= ay; iy++)
                for (int iz = 0; iz <= az; iz++)
                    W[ix][iy][iz] = W[ix + 1][iy][iz] + ABx * W[ix][iy][iz];

    return W[ax][ay][az];
}

// Compute <A| -Z/|r-C| |B> for a single primitive pair and a single nucleus.
// Returns the unnormalized primitive integral (coeff_product applied by caller).
//
// charge_exponent > 0 replaces the point charge by a normalized Gaussian
// charge (eta/pi)^1.5 exp(-eta |r-C|^2), i.e. the operator erf(sqrt(eta) r)/r
// (the 3-centre (ab|c) with c an s Gaussian). With s = eta/(zeta+eta) the OS
// recurrence is the point-charge one with PC -> s PC, the (m+1) term of the
// a/2zeta step scaled by s, T -> s T, and the prefactor by sqrt(s). eta -> inf
// (s = 1) is the point charge. Used by the SWIG C-PCM cavity (pcm.cpp).
static double _os_nuclear_primitive(
    const HartreeFock::PrimitivePair &pp,
    const int lAx, const int lAy, const int lAz,
    const int lBx, const int lBy, const int lBz,
    const double ABx, const double ABy, const double ABz,
    const Eigen::Vector3d &nuc_pos,
    const double charge_exponent = 0.0)
{
    const int L = lAx + lAy + lAz + lBx + lBy + lBz;
    const double s = charge_exponent > 0.0 ? charge_exponent / (pp.zeta + charge_exponent) : 1.0;

    // s (P - C)
    const double pCx = s * (pp.center[0] - nuc_pos[0]);
    const double pCy = s * (pp.center[1] - nuc_pos[1]);
    const double pCz = s * (pp.center[2] - nuc_pos[2]);
    const double T = pp.zeta * (pCx * pCx + pCy * pCy + pCz * pCz) / s;

    // pp.prefactor = (pi/zeta)^1.5 * exp(-alpha*beta/zeta * |AB|^2)
    // Nuclear prefactor = 2*pi/zeta * exp(-alpha*beta/zeta * |AB|^2)
    //                   = pp.prefactor * 2*pi/zeta * (zeta/pi)^1.5
    //                   = pp.prefactor * 2 * sqrt(zeta/pi)
    const double nuc_pref = pp.prefactor * 2.0 * std::sqrt(s * pp.zeta / std::numbers::pi);

    // VRR table V[ix][iy][iz][m]
    // Spatial dims: each axis runs 0..lAq+lBq ≤ 2*MAX_L, so VRR_DIM = 2*MAX_L+1.
    // m dimension: m+1 is accessed up to L+1 ≤ 2*MAX_L+1, so MMAX = 2*MAX_L+2.
    constexpr int MMAX = 2 * MAX_L + 2;
    // No initializer: every read below (VRR, the m=0 extraction, the HRR) is of
    // an entry the recurrence wrote first. Zero-filling the full 246 KB here
    // ran per primitive pair x charge x component and was most of setup
    // (docs/SCF_VS_PYSCF.md, S1).
    double V[VRR_DIM][VRR_DIM][VRR_DIM][MMAX];

    // Compute all Boys values
    for (int m = 0; m <= L; m++)
    {
        V[0][0][0][m] = nuc_pref * HartreeFock::Lookup::boys(m, T);
    }

    const double pAx = pp.pA[0], pAy = pp.pA[1], pAz = pp.pA[2];
    const double hiz = pp.inv_zeta * 0.5;
    const int lx_max = lAx + lBx;
    const int ly_max = lAy + lBy;
    const int lz_max = lAz + lBz;

    // x-VRR: V[ix][0][0][m]
    for (int ix = 1; ix <= lx_max; ix++)
    {
        for (int m = 0; m <= L - ix; m++)
        {
            V[ix][0][0][m] = pAx * V[ix - 1][0][0][m] - pCx * V[ix - 1][0][0][m + 1];
            if (ix > 1)
            {
                V[ix][0][0][m] += (ix - 1) * hiz * (V[ix - 2][0][0][m] - s * V[ix - 2][0][0][m + 1]);
            }
        }
    }

    // y-VRR: V[ix][iy][0][m]
    for (int ix = 0; ix <= lx_max; ix++)
    {
        for (int iy = 1; iy <= ly_max; iy++)
        {
            const int mmax = L - ix - iy;
            if (mmax < 0)
                continue;
            for (int m = 0; m <= mmax; m++)
            {
                V[ix][iy][0][m] = pAy * V[ix][iy - 1][0][m] - pCy * V[ix][iy - 1][0][m + 1];
                if (iy > 1)
                {
                    V[ix][iy][0][m] += (iy - 1) * hiz * (V[ix][iy - 2][0][m] - s * V[ix][iy - 2][0][m + 1]);
                }
            }
        }
    }

    // z-VRR: V[ix][iy][iz][m]
    for (int ix = 0; ix <= lx_max; ix++)
    {
        for (int iy = 0; iy <= ly_max; iy++)
        {
            for (int iz = 1; iz <= lz_max; iz++)
            {
                const int mmax = L - ix - iy - iz;
                if (mmax < 0)
                    continue;
                for (int m = 0; m <= mmax; m++)
                {
                    V[ix][iy][iz][m] = pAz * V[ix][iy][iz - 1][m] - pCz * V[ix][iy][iz - 1][m + 1];
                    if (iz > 1)
                    {
                        V[ix][iy][iz][m] += (iz - 1) * hiz * (V[ix][iy][iz - 2][m] - s * V[ix][iy][iz - 2][m + 1]);
                    }
                }
            }
        }
    }

    // Extract m=0 slice for HRR (only [0, l*_max] is read, all of it written)
    double V0[VRR_DIM][VRR_DIM][VRR_DIM];
    for (int ix = 0; ix <= lx_max; ix++)
    {
        for (int iy = 0; iy <= ly_max; iy++)
        {
            for (int iz = 0; iz <= lz_max; iz++)
            {
                V0[ix][iy][iz] = V[ix][iy][iz][0];
            }
        }
    }

    // HRR: transfer angular momentum to B
    return _nuclear_hrr(V0, lAx, lAy, lAz, lBx, lBy, lBz, ABx, ABy, ABz);
}

Eigen::MatrixXd HartreeFock::ObaraSaika::_compute_nuclear_attraction(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const HartreeFock::Molecule &molecule,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    std::vector<HartreeFock::ExternalCharge> charges;
    charges.reserve(molecule.natoms);
    for (std::size_t a = 0; a < molecule.natoms; ++a)
    {
        // Ghost atoms (BSSE counterpoise) have zero nuclear charge and so add
        // nothing to the electron–nucleus attraction; skip them.
        const double Z = molecule.nuclear_charge(a);
        if (Z == 0.0)
            continue;
        charges.push_back(
            HartreeFock::ExternalCharge{
                .position = Eigen::Vector3d(
                    molecule._standard(a, 0),
                    molecule._standard(a, 1),
                    molecule._standard(a, 2)),
                .charge = Z});
    }

    return ::compute_external_charge_attraction_impl(shell_pairs, nbasis, charges, sym_ops);
}

Eigen::MatrixXd HartreeFock::ObaraSaika::_compute_external_charge_attraction(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const std::vector<HartreeFock::ExternalCharge> &charges,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    return ::compute_external_charge_attraction_impl(shell_pairs, nbasis, charges, sym_ops);
}

// ─── 4-center ERI: VRR ───────────────────────────────────────────────────────
//
// Builds V[ax][ay][az][cx][cy][cz][m] for a single primitive quartet.
// ax runs 0..lABx (= lAx+lBx), cy runs 0..lCDy, etc.
// On return, V[...][0] holds (a 0 | c 0)^{m=0} ready for the HRR stage.
//
// Recurrences (Obara-Saika 1986, Eq. 6):
//   (a+1_q 0|c 0)^m = PA_q (a0|c0)^m + WP_q (a0|c0)^{m+1}
//                   + (a_q/2ζ)[(a-1_q 0|c0)^m - (ρ/ζ)(a-1_q 0|c0)^{m+1}]
//                   + (c_q/2δ)(a-1_q 0|c-1_q 0)^{m+1}
//
//   (a 0|c+1_q 0)^m = QC_q (a0|c0)^m + WQ_q (a0|c0)^{m+1}
//                   + (c_q/2ζ')[(a0|c-1_q 0)^m - (ρ/ζ')(a0|c-1_q 0)^{m+1}]
//                   + (a_q/2δ)(a-1_q 0|c-1_q 0)^{m+1}
static void _eri_vrr(
    const HartreeFock::PrimitivePair &ppAB,
    const HartreeFock::PrimitivePair &ppCD,
    const int lABx, const int lABy, const int lABz,
    const int lCDx, const int lCDy, const int lCDz,
    EriScratch &scratch,
    HartreeFock::ERIKernel kernel,
    double omega)
{
    const double zetaAB = ppAB.zeta;
    const double zetaCD = ppCD.zeta;
    const double delta = zetaAB + zetaCD;
    const double rho = zetaAB * zetaCD / delta;
    const ScreenedKernelData screen = screened_kernel_data(rho, kernel, omega);
    const double effective_rho = screen.rho;

    const double inv_2_zetaAB = 0.5 / zetaAB;
    const double inv_2_zetaCD = 0.5 / zetaCD;
    const double inv_2_delta =
        (0.5 / delta) *
        ((kernel == HartreeFock::ERIKernel::Coulomb) ? 1.0 : screen.boys_scale);
    const double rho_over_zetaAB = effective_rho / zetaAB;
    const double rho_over_zetaCD = effective_rho / zetaCD;

    const auto &P = ppAB.center;
    const auto &Q = ppCD.center;

    // W = weighted average of Gaussian product centers
    const double Wx = (zetaAB * P[0] + zetaCD * Q[0]) / delta;
    const double Wy = (zetaAB * P[1] + zetaCD * Q[1]) / delta;
    const double Wz = (zetaAB * P[2] + zetaCD * Q[2]) / delta;

    // WP = W - P,  WQ = W - Q
    const double wpwq_scale =
        (kernel == HartreeFock::ERIKernel::Coulomb) ? 1.0 : screen.boys_scale;
    const double WPx = (Wx - P[0]) * wpwq_scale;
    const double WPy = (Wy - P[1]) * wpwq_scale;
    const double WPz = (Wz - P[2]) * wpwq_scale;
    const double WQx = (Wx - Q[0]) * wpwq_scale;
    const double WQy = (Wy - Q[1]) * wpwq_scale;
    const double WQz = (Wz - Q[2]) * wpwq_scale;

    // PA = P - A = ppAB.pA;  QC = Q - C = ppCD.pA (since ppCD.A is shell C)
    const double PAx = ppAB.pA[0], PAy = ppAB.pA[1], PAz = ppAB.pA[2];
    const double QCx = ppCD.pA[0], QCy = ppCD.pA[1], QCz = ppCD.pA[2];

    const double PQx = P[0] - Q[0], PQy = P[1] - Q[1], PQz = P[2] - Q[2];
    const double T = screen.boys_scale * rho * (PQx * PQx + PQy * PQy + PQz * PQz);

    const int MMAX = lABx + lABy + lABz + lCDx + lCDy + lCDz;

    const double prefac =
        ppAB.prefactor * ppCD.prefactor * 2.0 * std::sqrt(rho / std::numbers::pi) *
        screen.prefactor_scale;

    // ── Seed ─────────────────────────────────────────────────────────────────
    // One vector Boys call fills F_0..F_MMAX for this T, sharing the table-index
    // setup across all orders (was ~26% of the Fock build as MMAX+1 scalar
    // boys() calls). Bitwise-identical to the per-order loop. MMAX here is the
    // per-quartet total AM lABx+..+lCDz, bounded by L_A+L_B+L_C+L_D <= 4*MAX_L.
    double F[4 * MAX_L + 1];
    HartreeFock::Lookup::boys_vec(T, std::span<double>(F, MMAX + 1));
    for (int m = 0; m <= MMAX; ++m)
        scratch.v(0, 0, 0, 0, 0, 0, m) = prefac * F[m];

    // ── A-VRR: x-axis ─────────────────────────────────────────────────────
    for (int ax = 1; ax <= lABx; ++ax)
    {
        const int mlim = MMAX - ax;
        for (int m = 0; m <= mlim; ++m)
        {
            scratch.v(ax, 0, 0, 0, 0, 0, m) =
                PAx * scratch.v(ax - 1, 0, 0, 0, 0, 0, m) +
                WPx * scratch.v(ax - 1, 0, 0, 0, 0, 0, m + 1);
            if (ax > 1)
                scratch.v(ax, 0, 0, 0, 0, 0, m) +=
                    (ax - 1) * inv_2_zetaAB *
                    (scratch.v(ax - 2, 0, 0, 0, 0, 0, m) -
                     rho_over_zetaAB * scratch.v(ax - 2, 0, 0, 0, 0, 0, m + 1));
        }
    }

    // ── A-VRR: y-axis ─────────────────────────────────────────────────────
    for (int ax = 0; ax <= lABx; ++ax)
    {
        for (int ay = 1; ay <= lABy; ++ay)
        {
            const int mlim = MMAX - ax - ay;
            if (mlim < 0)
                continue;
            for (int m = 0; m <= mlim; ++m)
            {
                scratch.v(ax, ay, 0, 0, 0, 0, m) =
                    PAy * scratch.v(ax, ay - 1, 0, 0, 0, 0, m) +
                    WPy * scratch.v(ax, ay - 1, 0, 0, 0, 0, m + 1);
                if (ay > 1)
                    scratch.v(ax, ay, 0, 0, 0, 0, m) +=
                        (ay - 1) * inv_2_zetaAB *
                        (scratch.v(ax, ay - 2, 0, 0, 0, 0, m) -
                         rho_over_zetaAB * scratch.v(ax, ay - 2, 0, 0, 0, 0, m + 1));
            }
        }
    }

    // ── A-VRR: z-axis ─────────────────────────────────────────────────────
    for (int ax = 0; ax <= lABx; ++ax)
    {
        for (int ay = 0; ay <= lABy; ++ay)
        {
            for (int az = 1; az <= lABz; ++az)
            {
                const int mlim = MMAX - ax - ay - az;
                if (mlim < 0)
                    continue;
                for (int m = 0; m <= mlim; ++m)
                {
                    scratch.v(ax, ay, az, 0, 0, 0, m) =
                        PAz * scratch.v(ax, ay, az - 1, 0, 0, 0, m) +
                        WPz * scratch.v(ax, ay, az - 1, 0, 0, 0, m + 1);
                    if (az > 1)
                        scratch.v(ax, ay, az, 0, 0, 0, m) +=
                            (az - 1) * inv_2_zetaAB *
                            (scratch.v(ax, ay, az - 2, 0, 0, 0, m) -
                             rho_over_zetaAB * scratch.v(ax, ay, az - 2, 0, 0, 0, m + 1));
                }
            }
        }
    }

    // ── C-VRR: x-axis ─────────────────────────────────────────────────────
    for (int ax = 0; ax <= lABx; ++ax)
    {
        for (int ay = 0; ay <= lABy; ++ay)
        {
            for (int az = 0; az <= lABz; ++az)
            {
                for (int cx = 1; cx <= lCDx; ++cx)
                {
                    const int mlim = MMAX - ax - ay - az - cx;
                    if (mlim < 0)
                        continue;
                    for (int m = 0; m <= mlim; ++m)
                    {
                        scratch.v(ax, ay, az, cx, 0, 0, m) =
                            QCx * scratch.v(ax, ay, az, cx - 1, 0, 0, m) +
                            WQx * scratch.v(ax, ay, az, cx - 1, 0, 0, m + 1);
                        if (cx > 1)
                            scratch.v(ax, ay, az, cx, 0, 0, m) +=
                                (cx - 1) * inv_2_zetaCD *
                                (scratch.v(ax, ay, az, cx - 2, 0, 0, m) -
                                 rho_over_zetaCD * scratch.v(ax, ay, az, cx - 2, 0, 0, m + 1));
                        if (ax > 0)
                            scratch.v(ax, ay, az, cx, 0, 0, m) +=
                                ax * inv_2_delta * scratch.v(ax - 1, ay, az, cx - 1, 0, 0, m + 1);
                    }
                }
            }
        }
    }

    // ── C-VRR: y-axis ─────────────────────────────────────────────────────
    for (int ax = 0; ax <= lABx; ++ax)
    {
        for (int ay = 0; ay <= lABy; ++ay)
        {
            for (int az = 0; az <= lABz; ++az)
            {
                for (int cx = 0; cx <= lCDx; ++cx)
                {
                    for (int cy = 1; cy <= lCDy; ++cy)
                    {
                        const int mlim = MMAX - ax - ay - az - cx - cy;
                        if (mlim < 0)
                            continue;
                        for (int m = 0; m <= mlim; ++m)
                        {
                            scratch.v(ax, ay, az, cx, cy, 0, m) =
                                QCy * scratch.v(ax, ay, az, cx, cy - 1, 0, m) +
                                WQy * scratch.v(ax, ay, az, cx, cy - 1, 0, m + 1);
                            if (cy > 1)
                                scratch.v(ax, ay, az, cx, cy, 0, m) +=
                                    (cy - 1) * inv_2_zetaCD *
                                    (scratch.v(ax, ay, az, cx, cy - 2, 0, m) -
                                     rho_over_zetaCD * scratch.v(ax, ay, az, cx, cy - 2, 0, m + 1));
                            if (ay > 0)
                                scratch.v(ax, ay, az, cx, cy, 0, m) +=
                                    ay * inv_2_delta * scratch.v(ax, ay - 1, az, cx, cy - 1, 0, m + 1);
                        }
                    }
                }
            }
        }
    }

    // ── C-VRR: z-axis ─────────────────────────────────────────────────────
    for (int ax = 0; ax <= lABx; ++ax)
    {
        for (int ay = 0; ay <= lABy; ++ay)
        {
            for (int az = 0; az <= lABz; ++az)
            {
                for (int cx = 0; cx <= lCDx; ++cx)
                {
                    for (int cy = 0; cy <= lCDy; ++cy)
                    {
                        for (int cz = 1; cz <= lCDz; ++cz)
                        {
                            const int mlim = MMAX - ax - ay - az - cx - cy - cz;
                            if (mlim < 0)
                                continue;
                            for (int m = 0; m <= mlim; ++m)
                            {
                                scratch.v(ax, ay, az, cx, cy, cz, m) =
                                    QCz * scratch.v(ax, ay, az, cx, cy, cz - 1, m) +
                                    WQz * scratch.v(ax, ay, az, cx, cy, cz - 1, m + 1);
                                if (cz > 1)
                                    scratch.v(ax, ay, az, cx, cy, cz, m) +=
                                        (cz - 1) * inv_2_zetaCD *
                                        (scratch.v(ax, ay, az, cx, cy, cz - 2, m) -
                                         rho_over_zetaCD * scratch.v(ax, ay, az, cx, cy, cz - 2, m + 1));
                                if (az > 0)
                                    scratch.v(ax, ay, az, cx, cy, cz, m) +=
                                        az * inv_2_delta * scratch.v(ax, ay, az - 1, cx, cy, cz - 1, m + 1);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ─── 4-center ERI: A→B HRR on 6D array ──────────────────────────────────────
//
// Modifies W[ax][ay][az][cx][cy][cz] in-place using the same 3-phase iterative
// sweep as _nuclear_hrr, but keeping the CD indices in the inner loop so all
// (cx,cy,cz) entries are updated simultaneously.
//
// After this call, W[lAx][lAy][lAz][cx][cy][cz] = (lA lB | cx cy cz 0).
static void _eri_hrr_ab(
    EriScratch &scratch,
    const int lAx, const int lAy, const int lAz,
    const int lBx, const int lBy, const int lBz,
    const int lCDx, const int lCDy, const int lCDz,
    const double ABx, const double ABy, const double ABz)
{
    // Phase 1: transfer lBz quanta from az to bz
    for (int kz = 0; kz < lBz; ++kz)
        for (int ax = 0; ax <= lAx + lBx; ++ax)
            for (int ay = 0; ay <= lAy + lBy; ++ay)
                for (int az = 0; az <= lAz + lBz - kz - 1; ++az)
                    for (int cx = 0; cx <= lCDx; ++cx)
                        for (int cy = 0; cy <= lCDy; ++cy)
                            for (int cz = 0; cz <= lCDz; ++cz)
                                scratch.h(ax, ay, az, cx, cy, cz) =
                                    scratch.h(ax, ay, az + 1, cx, cy, cz) +
                                    ABz * scratch.h(ax, ay, az, cx, cy, cz);

    // Phase 2: transfer lBy quanta (az range now [0, lAz])
    for (int ky = 0; ky < lBy; ++ky)
        for (int ax = 0; ax <= lAx + lBx; ++ax)
            for (int ay = 0; ay <= lAy + lBy - ky - 1; ++ay)
                for (int az = 0; az <= lAz; ++az)
                    for (int cx = 0; cx <= lCDx; ++cx)
                        for (int cy = 0; cy <= lCDy; ++cy)
                            for (int cz = 0; cz <= lCDz; ++cz)
                                scratch.h(ax, ay, az, cx, cy, cz) =
                                    scratch.h(ax, ay + 1, az, cx, cy, cz) +
                                    ABy * scratch.h(ax, ay, az, cx, cy, cz);

    // Phase 3: transfer lBx quanta (ay range now [0, lAy])
    for (int kx = 0; kx < lBx; ++kx)
        for (int ax = 0; ax <= lAx + lBx - kx - 1; ++ax)
            for (int ay = 0; ay <= lAy; ++ay)
                for (int az = 0; az <= lAz; ++az)
                    for (int cx = 0; cx <= lCDx; ++cx)
                        for (int cy = 0; cy <= lCDy; ++cy)
                            for (int cz = 0; cz <= lCDz; ++cz)
                                scratch.h(ax, ay, az, cx, cy, cz) =
                                    scratch.h(ax + 1, ay, az, cx, cy, cz) +
                                    ABx * scratch.h(ax, ay, az, cx, cy, cz);
}

// ─── 4-center ERI: (a0|c0) block for one primitive quartet (OS-A4-0) ─────────
//
// Builds the contracted-shell `(a0|c0)^{m=0}` block for a single primitive
// pair and writes it into `scratch.h` (the m=0 slice of the VRR table). This
// is the per-primitive half of the OS ERI: VRR + m=0 extraction, with no HRR.
//
// Extracted from `_os_eri_primitive` with no behavior change. It is the seam
// the A4-1 hoist will exploit: instead of running HRR per primitive pair, the
// contracted driver will sum these `(a0|c0)` blocks across primitives (into a
// quartet-level accumulator) and run HRR once per shell quartet. The caller
// is responsible for `scratch.resize_for_quartet(...)` beforehand.
static void _os_eri_build_a0c0(
    const HartreeFock::PrimitivePair &ppAB,
    const HartreeFock::PrimitivePair &ppCD,
    const int lABx, const int lABy, const int lABz,
    const int lCDx, const int lCDy, const int lCDz,
    EriScratch &scratch,
    HartreeFock::ERIKernel kernel,
    double omega)
{
    // Build the quartet-sized VRR table in thread-local dynamic scratch.
    _eri_vrr(ppAB, ppCD, lABx, lABy, lABz, lCDx, lCDy, lCDz, scratch, kernel, omega);

    // Extract m=0 slice into the HRR buffer (the (a0|c0) block).
    for (int ax = 0; ax <= lABx; ++ax)
        for (int ay = 0; ay <= lABy; ++ay)
            for (int az = 0; az <= lABz; ++az)
                for (int cx = 0; cx <= lCDx; ++cx)
                    for (int cy = 0; cy <= lCDy; ++cy)
                        for (int cz = 0; cz <= lCDz; ++cz)
                            scratch.h(ax, ay, az, cx, cy, cz) =
                                scratch.v(ax, ay, az, cx, cy, cz, 0);
}

// ─── 4-center ERI: HRR an (a0|c0) block down to one component ERI (OS-A4-0) ──
//
// Consumes a filled `(a0|c0)` block in `scratch.h` (either from a single
// primitive pair or, after A4-1, the primitive-contracted accumulator) and
// runs the two HRR passes (A→B then C→D) to produce the final
// (lA lB | lC lD) Cartesian-component ERI. Modifies `scratch.h` in place.
//
// Extracted from `_os_eri_primitive` with no behavior change.
static double _os_eri_hrr_to_eri(
    EriScratch &scratch,
    const int lAx, const int lAy, const int lAz,
    const int lBx, const int lBy, const int lBz,
    const int lCx, const int lCy, const int lCz,
    const int lDx, const int lDy, const int lDz,
    const double ABx, const double ABy, const double ABz,
    const double CDx, const double CDy, const double CDz)
{
    const int lCDx = lCx + lDx, lCDy = lCy + lDy, lCDz = lCz + lDz;

    // A→B HRR: modifies the quartet-sized HRR scratch in-place.
    _eri_hrr_ab(scratch, lAx, lAy, lAz, lBx, lBy, lBz, lCDx, lCDy, lCDz, ABx, ABy, ABz);

    // Extract C-side slice at (lAx, lAy, lAz) for C→D HRR.
    // `_nuclear_hrr` only reads V0_CD[ix][iy][iz] for ix ≤ lCx+lDx = lCDx,
    // etc., which is exactly the range filled below, so no zero-init is
    // needed for the unused tail of the stack array.
    double V0_CD[VRR_DIM][VRR_DIM][VRR_DIM];
    for (int cx = 0; cx <= lCDx; ++cx)
        for (int cy = 0; cy <= lCDy; ++cy)
            for (int cz = 0; cz <= lCDz; ++cz)
                V0_CD[cx][cy][cz] = scratch.h(lAx, lAy, lAz, cx, cy, cz);

    // C→D HRR reusing the existing _nuclear_hrr (same 3-phase sweep)
    return _nuclear_hrr(V0_CD, lCx, lCy, lCz, lDx, lDy, lDz, CDx, CDy, CDz);
}

// ─── 4-center ERI: single primitive quartet ──────────────────────────────────
static double _os_eri_primitive(
    const HartreeFock::PrimitivePair &ppAB,
    const HartreeFock::PrimitivePair &ppCD,
    const int lAx, const int lAy, const int lAz,
    const int lBx, const int lBy, const int lBz,
    const int lCx, const int lCy, const int lCz,
    const int lDx, const int lDy, const int lDz,
    const double ABx, const double ABy, const double ABz,
    const double CDx, const double CDy, const double CDz,
    HartreeFock::ERIKernel kernel,
    double omega)
{
    const int lABx = lAx + lBx, lABy = lAy + lBy, lABz = lAz + lBz;
    const int lCDx = lCx + lDx, lCDy = lCy + lDy, lCDz = lCz + lDz;
    const int mmax = lABx + lABy + lABz + lCDx + lCDy + lCDz;

    EriScratch &scratch = _eri_scratch;
    scratch.resize_for_quartet(lABx, lABy, lABz, lCDx, lCDy, lCDz, mmax);

    _os_eri_build_a0c0(ppAB, ppCD, lABx, lABy, lABz, lCDx, lCDy, lCDz,
                       scratch, kernel, omega);

    return _os_eri_hrr_to_eri(scratch,
                              lAx, lAy, lAz, lBx, lBy, lBz,
                              lCx, lCy, lCz, lDx, lDy, lDz,
                              ABx, ABy, ABz, CDx, CDy, CDz);
}

// ─── Shell-block point-charge attraction ─────────────────────────────────────
//
// The point-charge integrals <mu| erf(sqrt(eta) r)/r |nu> (eta = 0: 1/r) are
// built per SHELL pair, not per Cartesian component pair. For one primitive
// pair and one charge the OS VRR (a+b|0)^(0) does not depend on how a+b is
// split between the shells, and the HRR to (a|b) is linear with a fixed AB,
// so the m = 0 slices are contracted over primitives (and over charges, for
// a summed matrix) first and transferred once per shell pair. The component
// norms multiply at the end. Before this every component pair reran the
// whole primitive VRR: 36 times for a (d|d) shell pair.
namespace
{
    struct NuclearShellBlock
    {
        const HartreeFock::ShellPair *pair = nullptr; // pair of the first components
        std::size_t a0 = 0, b0 = 0;                   // first AO of each shell
        int na = 0, nb = 0;                           // Cartesian components
        int L = 0;                                    // LA + LB
        bool diagonal = false;                        // same shell on both sides
        double inv_norm0 = 1.0;                       // 1 / (N_A0 N_B0) in coeff_product
    };

    struct NuclearShellBlocks
    {
        std::vector<NuclearShellBlock> blocks;
        std::vector<const HartreeFock::ContractedView *> ao_views;
    };

    // Groups the per-component shell-pair list into shell pairs. The pair of
    // first components is found by scanning, not by assuming the list order.
    NuclearShellBlocks nuclear_shell_blocks(
        const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t nbasis)
    {
        NuclearShellBlocks out;
        const auto groups = shell_groups_from_pairs(shell_pairs, nbasis, out.ao_views);
        std::vector<std::size_t> group_of(nbasis, 0);
        for (std::size_t g = 0; g < groups.size(); ++g)
            for (std::size_t c = 0; c < groups[g].n_components; ++c)
                group_of[groups[g].first_ao + c] = g;

        for (const auto &sp : shell_pairs)
        {
            const std::size_t gA = group_of[sp.A._index], gB = group_of[sp.B._index];
            if (sp.A._index != groups[gA].first_ao || sp.B._index != groups[gB].first_ao)
                continue;
            NuclearShellBlock b;
            b.pair = &sp;
            b.a0 = groups[gA].first_ao;
            b.b0 = groups[gB].first_ao;
            b.na = static_cast<int>(groups[gA].n_components);
            b.nb = static_cast<int>(groups[gB].n_components);
            b.L = static_cast<int>(sp.A._shell->_shell) + static_cast<int>(sp.B._shell->_shell);
            b.diagonal = gA == gB;
            b.inv_norm0 = 1.0 / (sp.A._component_norm * sp.B._component_norm);
            out.blocks.push_back(b);
        }
        return out;
    }

    using NuclearSlice = double[VRR_DIM][VRR_DIM][VRR_DIM];

    void zero_slice(NuclearSlice &W, int L)
    {
        for (int ix = 0; ix <= L; ++ix)
            for (int iy = 0; iy <= L - ix; ++iy)
                for (int iz = 0; iz <= L - ix - iy; ++iz)
                    W[ix][iy][iz] = 0.0;
    }

    // W[ix][iy][iz] += weight * (ix iy iz | 0)^(0) for ix + iy + iz <= L, one
    // primitive pair and one (point or Gaussian) charge. Same recurrence and
    // Gaussian-charge scaling as _os_nuclear_primitive, with batched Boys.
    // The optional (weight_a, Wa) and (weight_b, Wb) reuse the same VRR for the
    // gradient, whose basis-centre derivative needs 2 alpha- and 2 beta-
    // weighted slices that cannot be contracted over primitives together.
    void nuclear_vrr_accumulate(
        const HartreeFock::PrimitivePair &pp, int L,
        const Eigen::Vector3d &C, double eta, double weight, NuclearSlice &W,
        double weight_a = 0.0, NuclearSlice *Wa = nullptr,
        double weight_b = 0.0, NuclearSlice *Wb = nullptr)
    {
        const double s = eta > 0.0 ? eta / (pp.zeta + eta) : 1.0;
        const double pCx = s * (pp.center[0] - C[0]);
        const double pCy = s * (pp.center[1] - C[1]);
        const double pCz = s * (pp.center[2] - C[2]);
        const double T = pp.zeta * (pCx * pCx + pCy * pCy + pCz * pCz) / s;
        const double pref = pp.prefactor * 2.0 * std::sqrt(s * pp.zeta / std::numbers::pi);

        constexpr int MMAX = 2 * MAX_L + 2;
        double F[MMAX];
        HartreeFock::Lookup::boys_vec(T, std::span<double>(F, static_cast<std::size_t>(L + 1)));

        // Every entry read below is written first (triangle ix+iy+iz <= L).
        double V[VRR_DIM][VRR_DIM][VRR_DIM][MMAX];
        for (int m = 0; m <= L; ++m)
            V[0][0][0][m] = pref * F[m];

        const double pAx = pp.pA[0], pAy = pp.pA[1], pAz = pp.pA[2];
        const double hiz = pp.inv_zeta * 0.5;
        for (int ix = 1; ix <= L; ++ix)
            for (int m = 0; m <= L - ix; ++m)
            {
                V[ix][0][0][m] = pAx * V[ix - 1][0][0][m] - pCx * V[ix - 1][0][0][m + 1];
                if (ix > 1)
                    V[ix][0][0][m] += (ix - 1) * hiz * (V[ix - 2][0][0][m] - s * V[ix - 2][0][0][m + 1]);
            }
        for (int ix = 0; ix <= L; ++ix)
            for (int iy = 1; iy <= L - ix; ++iy)
                for (int m = 0; m <= L - ix - iy; ++m)
                {
                    V[ix][iy][0][m] = pAy * V[ix][iy - 1][0][m] - pCy * V[ix][iy - 1][0][m + 1];
                    if (iy > 1)
                        V[ix][iy][0][m] += (iy - 1) * hiz * (V[ix][iy - 2][0][m] - s * V[ix][iy - 2][0][m + 1]);
                }
        for (int ix = 0; ix <= L; ++ix)
            for (int iy = 0; iy <= L - ix; ++iy)
                for (int iz = 1; iz <= L - ix - iy; ++iz)
                    for (int m = 0; m <= L - ix - iy - iz; ++m)
                    {
                        V[ix][iy][iz][m] = pAz * V[ix][iy][iz - 1][m] - pCz * V[ix][iy][iz - 1][m + 1];
                        if (iz > 1)
                            V[ix][iy][iz][m] += (iz - 1) * hiz * (V[ix][iy][iz - 2][m] - s * V[ix][iy][iz - 2][m + 1]);
                    }

        for (int ix = 0; ix <= L; ++ix)
            for (int iy = 0; iy <= L - ix; ++iy)
                for (int iz = 0; iz <= L - ix - iy; ++iz)
                {
                    W[ix][iy][iz] += weight * V[ix][iy][iz][0];
                    if (Wa)
                    {
                        (*Wa)[ix][iy][iz] += weight_a * V[ix][iy][iz][0];
                        (*Wb)[ix][iy][iz] += weight_b * V[ix][iy][iz][0];
                    }
                }
    }

    // block[a * nb + b] = N_a N_b * HRR(W) for every component pair.
    void nuclear_block_from_slice(
        const NuclearShellBlock &blk, const NuclearShellBlocks &all,
        const NuclearSlice &W, double *block)
    {
        const auto &sp = *blk.pair;
        for (int a = 0; a < blk.na; ++a)
        {
            const auto *va = all.ao_views[blk.a0 + static_cast<std::size_t>(a)];
            for (int b = 0; b < blk.nb; ++b)
            {
                const auto *vb = all.ao_views[blk.b0 + static_cast<std::size_t>(b)];
                block[a * blk.nb + b] =
                    va->_component_norm * vb->_component_norm *
                    _nuclear_hrr(W, va->_cartesian[0], va->_cartesian[1], va->_cartesian[2],
                                 vb->_cartesian[0], vb->_cartesian[1], vb->_cartesian[2],
                                 sp.R[0], sp.R[1], sp.R[2]);
            }
        }
    }
} // namespace

static Eigen::MatrixXd compute_external_charge_attraction_impl(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const std::vector<HartreeFock::ExternalCharge> &charges,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    Eigen::MatrixXd V = Eigen::MatrixXd::Zero(nbasis, nbasis);
    const bool use_sym = use_symmetry_ops(sym_ops);
    const auto all = nuclear_shell_blocks(shell_pairs, nbasis);

#pragma omp parallel for schedule(dynamic)
    for (std::size_t k = 0; k < all.blocks.size(); ++k)
    {
        const auto &blk = all.blocks[k];
        NuclearSlice W;
        zero_slice(W, blk.L);
        for (const auto &charge : charges)
            for (const auto &pp : blk.pair->primitive_pairs)
                nuclear_vrr_accumulate(pp, blk.L, charge.position, charge.exponent,
                                       -charge.charge * pp.coeff_product * blk.inv_norm0, W);

        double block[(MAX_L + 1) * (MAX_L + 2) / 2 * (MAX_L + 1) * (MAX_L + 2) / 2];
        nuclear_block_from_slice(blk, all, W, block);

        for (int a = 0; a < blk.na; ++a)
            for (int b = 0; b < blk.nb; ++b)
            {
                std::size_t ii = blk.a0 + static_cast<std::size_t>(a);
                std::size_t jj = blk.b0 + static_cast<std::size_t>(b);
                if (ii > jj)
                    continue; // the diagonal block's lower half mirrors its upper half
                const double v_elem = block[a * blk.nb + b];
                if (!use_sym)
                {
                    V(ii, jj) = v_elem;
                    V(jj, ii) = v_elem;
                    continue;
                }
                // Only the orbit's canonical representative writes, so every
                // element has exactly one writer across the parallel loop.
                auto [orbit, forced_zero] = build_pair_orbit(ii, jj, *sym_ops);
                if (forced_zero || orbit.front().i != ii || orbit.front().j != jj)
                    continue;
                for (const auto &elem : orbit)
                {
                    const double ve = static_cast<double>(elem.sign) * v_elem;
                    V(elem.i, elem.j) = ve;
                    V(elem.j, elem.i) = ve;
                }
            }
    }

    return V;
}

// Electronic ESP at a list of points, fused: the density contraction happens
// inside the shell-pair sweep so no nbasis^2 matrix is ever materialized. See
// os.h for why this is not _compute_external_charge_attraction in a loop.
//
// Parallelized over POINTS, dynamically (mixed performance/efficiency cores
// finish equal static shares at different times). Each point is written by
// one thread and there is no cross-thread reduction, so the result is
// bitwise thread-count-invariant; the order over shell pairs is fixed.
Eigen::VectorXd HartreeFock::ObaraSaika::_compute_electronic_potential(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density,
    const std::vector<Eigen::Vector3d> &points,
    const std::vector<double> *exponents)
{
    const std::size_t npoints = points.size();
    Eigen::VectorXd phi = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(npoints));
    const auto all = nuclear_shell_blocks(shell_pairs, static_cast<std::size_t>(density.rows()));

#pragma omp parallel for schedule(dynamic, 8)
    for (std::size_t k = 0; k < npoints; k++)
    {
        const Eigen::Vector3d &r = points[k];
        const double eta = exponents ? (*exponents)[k] : 0.0;
        double acc = 0.0;
        double block[(MAX_L + 1) * (MAX_L + 2) / 2 * (MAX_L + 1) * (MAX_L + 2) / 2];

        for (const auto &blk : all.blocks)
        {
            NuclearSlice W;
            zero_slice(W, blk.L);
            for (const auto &pp : blk.pair->primitive_pairs)
                nuclear_vrr_accumulate(pp, blk.L, r, eta, pp.coeff_product * blk.inv_norm0, W);
            nuclear_block_from_slice(blk, all, W, block);

            // An off-diagonal shell pair stands for both (A,B) and (B,A)
            // blocks of the symmetric density contraction P : V.
            double s = 0.0;
            for (int a = 0; a < blk.na; ++a)
                for (int b = 0; b < blk.nb; ++b)
                    s += density(static_cast<Eigen::Index>(blk.a0 + a), static_cast<Eigen::Index>(blk.b0 + b)) *
                         block[a * blk.nb + b];
            acc += (blk.diagonal ? 1.0 : 2.0) * s;
        }

        phi(static_cast<Eigen::Index>(k)) = acc;
    }

    return phi;
}

// Nuclear gradient of E = sum_k w_k (P : V^k), the weighted electronic
// potentials of _compute_electronic_potential, with charge k moving rigidly
// with atom point_atom[k]. Per shell pair (A, B) and per owning atom g:
//   - one VRR to L+1 per primitive pair and charge, accumulated into three
//     slices weighted by w, 2 alpha w and 2 beta w;
//   - d/dA_q (a|b) = 2 alpha (a+1_q|b) - a_q (a-1_q|b), and the same on b;
//   - the charge-centre term is -(dA + dB): the integral depends only on
//     relative positions.
// Results are stored per (block, atom) and summed serially in block order, so
// the gradient is bitwise thread-count invariant.
std::expected<Eigen::MatrixXd, std::string> HartreeFock::ObaraSaika::_compute_electronic_potential_gradient(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density,
    const std::vector<Eigen::Vector3d> &points,
    const std::vector<double> *exponents,
    const Eigen::VectorXd &weights,
    const std::vector<std::size_t> &point_atom,
    const std::vector<int> &ao_atom,
    const std::size_t natoms)
{
    const auto all = nuclear_shell_blocks(shell_pairs, static_cast<std::size_t>(density.rows()));
    for (const auto &blk : all.blocks)
        if (blk.L + 1 > 2 * MAX_L)
            return std::unexpected(std::format(
                "electronic-potential gradient: shell pair with L_A + L_B = {} exceeds the supported {}",
                blk.L, 2 * MAX_L - 1));

    std::vector<std::vector<std::size_t>> by_atom(natoms);
    for (std::size_t k = 0; k < points.size(); ++k)
        by_atom[point_atom[k]].push_back(k);

    // per[block * natoms + g] = {dA_x, dA_y, dA_z, dB_x, dB_y, dB_z}
    std::vector<std::array<double, 6>> per(all.blocks.size() * natoms, std::array<double, 6>{});

#pragma omp parallel for schedule(dynamic)
    for (std::size_t kb = 0; kb < all.blocks.size(); ++kb)
    {
        const auto &blk = all.blocks[kb];
        const auto &sp = *blk.pair;
        const int L1 = blk.L + 1;
        const double factor = blk.diagonal ? 1.0 : 2.0;
        NuclearSlice W, Wa, Wb;

        for (std::size_t g = 0; g < natoms; ++g)
        {
            if (by_atom[g].empty())
                continue;
            zero_slice(W, L1);
            zero_slice(Wa, L1);
            zero_slice(Wb, L1);
            for (const std::size_t k : by_atom[g])
            {
                const double eta = exponents ? (*exponents)[k] : 0.0;
                const double wk = weights(static_cast<Eigen::Index>(k));
                for (const auto &pp : sp.primitive_pairs)
                {
                    const double w = wk * pp.coeff_product * blk.inv_norm0;
                    nuclear_vrr_accumulate(pp, L1, points[k], eta, w, W,
                                           2.0 * pp.alpha * w, &Wa, 2.0 * pp.beta * w, &Wb);
                }
            }

            auto &out = per[kb * natoms + g];
            for (int a = 0; a < blk.na; ++a)
            {
                const auto *va = all.ao_views[blk.a0 + static_cast<std::size_t>(a)];
                for (int b = 0; b < blk.nb; ++b)
                {
                    const auto *vb = all.ao_views[blk.b0 + static_cast<std::size_t>(b)];
                    const double pn = factor * va->_component_norm * vb->_component_norm *
                                      density(static_cast<Eigen::Index>(blk.a0 + a),
                                              static_cast<Eigen::Index>(blk.b0 + b));
                    if (pn == 0.0)
                        continue;
                    const auto hrr = [&](const NuclearSlice &S, std::array<int, 3> ca, std::array<int, 3> cb)
                    { return _nuclear_hrr(S, ca[0], ca[1], ca[2], cb[0], cb[1], cb[2], sp.R[0], sp.R[1], sp.R[2]); };
                    const std::array<int, 3> ca{va->_cartesian[0], va->_cartesian[1], va->_cartesian[2]};
                    const std::array<int, 3> cb{vb->_cartesian[0], vb->_cartesian[1], vb->_cartesian[2]};
                    for (int q = 0; q < 3; ++q)
                    {
                        auto up = ca, dn = ca;
                        ++up[q];
                        double dA = hrr(Wa, up, cb);
                        if (ca[q] > 0)
                        {
                            --dn[q];
                            dA -= ca[q] * hrr(W, dn, cb);
                        }
                        auto bup = cb, bdn = cb;
                        ++bup[q];
                        double dB = hrr(Wb, ca, bup);
                        if (cb[q] > 0)
                        {
                            --bdn[q];
                            dB -= cb[q] * hrr(W, ca, bdn);
                        }
                        out[q] += pn * dA;
                        out[3 + q] += pn * dB;
                    }
                }
            }
        }
    }

    Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(natoms), 3);
    for (std::size_t kb = 0; kb < all.blocks.size(); ++kb)
    {
        const auto atomA = static_cast<Eigen::Index>(ao_atom[all.blocks[kb].a0]);
        const auto atomB = static_cast<Eigen::Index>(ao_atom[all.blocks[kb].b0]);
        for (std::size_t g = 0; g < natoms; ++g)
        {
            const auto &d = per[kb * natoms + g];
            for (int q = 0; q < 3; ++q)
            {
                grad(atomA, q) += d[q];
                grad(atomB, q) += d[3 + q];
                grad(static_cast<Eigen::Index>(g), q) -= d[q] + d[3 + q];
            }
        }
    }
    return grad;
}

// Contract the per-primitive (a0|c0; m=0) blocks across all primitive pairs
// into `scratch.a0c0_data`, mirroring HGP's `hgp_contract_a0c0`. The caller's
// `scratch` is (re)sized and the accumulator zeroed by resize_for_quartet, so a
// single fresh contraction lands here. `_os_eri_build_a0c0` writes each pair's
// block into `scratch.h` (the hrr buffer doubles as per-pair VRR scratch — it
// is only read after the accumulation loop), and we sum it in flat over
// `spatial_size`, exactly the contiguous accumulation order HGP uses.
static void _os_contract_a0c0(
    const HartreeFock::ShellPair &spAB,
    const HartreeFock::ShellPair &spCD,
    EriScratch &scratch,
    const int lABx, const int lABy, const int lABz,
    const int lCDx, const int lCDy, const int lCDz,
    HartreeFock::ERIKernel kernel,
    double omega)
{
    const int mmax = lABx + lABy + lABz + lCDx + lCDy + lCDz;
    scratch.resize_for_quartet(lABx, lABy, lABz, lCDx, lCDy, lCDz, mmax);

    for (const auto &ppAB : spAB.primitive_pairs)
        for (const auto &ppCD : spCD.primitive_pairs)
        {
            _os_eri_build_a0c0(ppAB, ppCD, lABx, lABy, lABz, lCDx, lCDy, lCDz,
                               scratch, kernel, omega);
            const double w = ppAB.coeff_product * ppCD.coeff_product;
            for (std::size_t n = 0; n < scratch.spatial_size; ++n)
                scratch.a0c0_data[n] += w * scratch.hrr_data[n];
        }
}

// ─── 4-center ERI: contracted shell quartet, one kernel (OS-A4-1) ─────────────
//
// Hoisted base: contract (a0|c0) across all primitive pairs, copy the
// accumulator into the HRR buffer, then run both HRR passes ONCE per shell
// quartet instead of once per primitive pair. Algebraically identical to the
// per-pair form because HRR is linear in the (a0|c0) block (same argument and
// structure as HGP's hgp_contracted_eri_weighted_base).
static double _contracted_eri_base(
    const HartreeFock::ShellPair &spAB,
    const HartreeFock::ShellPair &spCD,
    const int lAx, const int lAy, const int lAz,
    const int lBx, const int lBy, const int lBz,
    const int lCx, const int lCy, const int lCz,
    const int lDx, const int lDy, const int lDz,
    HartreeFock::ERIKernel kernel,
    double omega)
{
    const int lABx = lAx + lBx, lABy = lAy + lBy, lABz = lAz + lBz;
    const int lCDx = lCx + lDx, lCDy = lCy + lDy, lCDz = lCz + lDz;

    EriScratch &scratch = _eri_scratch;
    _os_contract_a0c0(spAB, spCD, scratch, lABx, lABy, lABz, lCDx, lCDy, lCDz,
                      kernel, omega);

    // Move the contracted accumulator into the HRR working buffer.
    std::copy(scratch.a0c0_data, scratch.a0c0_data + scratch.spatial_size,
              scratch.hrr_data);

    const double ABx = spAB.R[0], ABy = spAB.R[1], ABz = spAB.R[2];
    const double CDx = spCD.R[0], CDy = spCD.R[1], CDz = spCD.R[2];
    return _os_eri_hrr_to_eri(scratch,
                              lAx, lAy, lAz, lBx, lBy, lBz,
                              lCx, lCy, lCz, lDx, lDy, lDz,
                              ABx, ABy, ABz, CDx, CDy, CDz);
}

// ─── 4-center ERI: contracted shell quartet ──────────────────────────────────
//
// Kernel dispatch mirroring HGP's hgp_contracted_eri_weighted: Coulomb and
// LongRange run a single hoisted contraction; ShortRange is the linear
// combination (full − long_range), each computed with its own hoisted pass.
static double _contracted_eri(
    const HartreeFock::ShellPair &spAB,
    const HartreeFock::ShellPair &spCD,
    const int lAx, const int lAy, const int lAz,
    const int lBx, const int lBy, const int lBz,
    const int lCx, const int lCy, const int lCz,
    const int lDx, const int lDy, const int lDz,
    HartreeFock::ERIKernel kernel,
    double omega)
{
    if (kernel != HartreeFock::ERIKernel::ShortRange)
        return _contracted_eri_base(spAB, spCD,
                                    lAx, lAy, lAz, lBx, lBy, lBz,
                                    lCx, lCy, lCz, lDx, lDy, lDz,
                                    kernel, omega);

    if (omega <= 0.0)
        return 0.0;

    return _contracted_eri_base(spAB, spCD,
                                lAx, lAy, lAz, lBx, lBy, lBz,
                                lCx, lCy, lCz, lDx, lDy, lDz,
                                HartreeFock::ERIKernel::Coulomb, 0.0) -
           _contracted_eri_base(spAB, spCD,
                                lAx, lAy, lAz, lBx, lBy, lBz,
                                lCx, lCy, lCz, lDx, lDy, lDz,
                                HartreeFock::ERIKernel::LongRange, omega);
}

double HartreeFock::ObaraSaika::_contracted_eri_elem(
    const HartreeFock::ShellPair &spAB,
    const HartreeFock::ShellPair &spCD,
    int lAx, int lAy, int lAz,
    int lBx, int lBy, int lBz,
    int lCx, int lCy, int lCz,
    int lDx, int lDy, int lDz,
    HartreeFock::ERIKernel kernel,
    double omega)
{
    return _contracted_eri(spAB, spCD,
                           lAx, lAy, lAz, lBx, lBy, lBz,
                           lCx, lCy, lCz, lDx, lDy, lDz,
                           kernel, omega);
}

// ─── Shell-quartet block kernel (H-10 step 2a) ───────────────────────────────
//
// Compute every Cartesian-component ERI of a shell quartet (A B | C D) in one
// call, filling a caller-provided flat buffer in [a][b][c][d] row-major order
// (a fastest-varying is d). This is purely an *iteration-shape* refactor: it
// loops the four shells' Cartesian components and calls the existing per-
// component _contracted_eri once per (a,b,c,d), constructing each component's
// ShellPair from the real ContractedView entries in Basis::_basis_functions —
// exactly as build_shellpairs does, so the per-component _component_norm folded
// into PrimitivePair is identical and the values are bitwise-identical to the
// current per-AO path.
//
// It does NOT yet hoist the per-primitive seed work across components (that is
// step 2d) and is NOT yet wired into any entry point (that is step 2b/2c). It
// exists so the block shape can be validated against the per-AO kernel before
// any entry point routes through it. blockAB stride is n_c*n_d.
//
// Returns block[(a*n_b + b)*(n_c*n_d) + (c*n_d + d)] for a in A's components,
// b in B's, c in C's, d in D's, where n_x = group.n_components.
void HartreeFock::ObaraSaika::_contracted_eri_block(
    const HartreeFock::Basis &basis,
    const ShellGroup &gA, const ShellGroup &gB,
    const ShellGroup &gC, const ShellGroup &gD,
    HartreeFock::ERIKernel kernel,
    double omega,
    double *block)
{
    const std::size_t nA = gA.n_components;
    const std::size_t nB = gB.n_components;
    const std::size_t nC = gC.n_components;
    const std::size_t nD = gD.n_components;
    const std::size_t nCD = nC * nD;

    for (std::size_t a = 0; a < nA; ++a)
    {
        const HartreeFock::ContractedView &cvA = basis._basis_functions[gA.first_ao + a];
        for (std::size_t b = 0; b < nB; ++b)
        {
            const HartreeFock::ContractedView &cvB = basis._basis_functions[gB.first_ao + b];
            // Per-component AB ShellPair: identical construction to build_shellpairs,
            // so it carries cvA._component_norm * cvB._component_norm in its
            // PrimitivePair coeff_product.
            const HartreeFock::ShellPair spAB(cvA, cvB);
            const int lAx = cvA._cartesian[0], lAy = cvA._cartesian[1], lAz = cvA._cartesian[2];
            const int lBx = cvB._cartesian[0], lBy = cvB._cartesian[1], lBz = cvB._cartesian[2];

            for (std::size_t c = 0; c < nC; ++c)
            {
                const HartreeFock::ContractedView &cvC = basis._basis_functions[gC.first_ao + c];
                for (std::size_t d = 0; d < nD; ++d)
                {
                    const HartreeFock::ContractedView &cvD = basis._basis_functions[gD.first_ao + d];
                    const HartreeFock::ShellPair spCD(cvC, cvD);
                    const int lCx = cvC._cartesian[0], lCy = cvC._cartesian[1], lCz = cvC._cartesian[2];
                    const int lDx = cvD._cartesian[0], lDy = cvD._cartesian[1], lDz = cvD._cartesian[2];

                    block[(a * nB + b) * nCD + (c * nD + d)] =
                        _contracted_eri(spAB, spCD,
                                        lAx, lAy, lAz, lBx, lBy, lBz,
                                        lCx, lCy, lCz, lDx, lDy, lDz,
                                        kernel, omega);
                }
            }
        }
    }
}

// ─── Gradient: derivative integral helpers ────────────────────────────────────
//
// Thread-local scratch for nuclear dVRR (two arrays: V and dV per direction).
// MMAX_NUC_D = 2*MAX_L+4 ensures F_{m+1} is always available at the base case.
static constexpr int MMAX_NUC_D = 2 * MAX_L + 4;
static thread_local double _nuc_vrr_d[VRR_DIM][VRR_DIM][VRR_DIM][MMAX_NUC_D];
static thread_local double _nuc_dvrr_d[VRR_DIM][VRR_DIM][VRR_DIM][MMAX_NUC_D];

// Raw (S3d, T3d) primitive products at given AM without scale factor.
// Identical formula to _compute_3d_overlap_kinetic but accepts explicit AM.
static std::pair<double, double> _st_raw(
    double hiz, const Eigen::Vector3d &pA, const Eigen::Vector3d &pB, double beta,
    int lAx, int lAy, int lAz, int lBx, int lBy, int lBz)
{
    using HartreeFock::ObaraSaika::_os_1d;
    const double Sx = _os_1d(hiz, pA[0], pB[0], lAx, lBx);
    const double Sy = _os_1d(hiz, pA[1], pB[1], lAy, lBy);
    const double Sz = _os_1d(hiz, pA[2], pB[2], lAz, lBz);

    const double Sxp = _os_1d(hiz, pA[0], pB[0], lAx, lBx + 2);
    const double Syp = _os_1d(hiz, pA[1], pB[1], lAy, lBy + 2);
    const double Szp = _os_1d(hiz, pA[2], pB[2], lAz, lBz + 2);
    const double Sxm = (lBx >= 2) ? _os_1d(hiz, pA[0], pB[0], lAx, lBx - 2) : 0.0;
    const double Sym = (lBy >= 2) ? _os_1d(hiz, pA[1], pB[1], lAy, lBy - 2) : 0.0;
    const double Szm = (lBz >= 2) ? _os_1d(hiz, pA[2], pB[2], lAz, lBz - 2) : 0.0;

    const double b2 = beta * beta;
    const double Tx = -0.5 * lBx * (lBx - 1) * Sxm + beta * (2 * lBx + 1) * Sx - 2.0 * b2 * Sxp;
    const double Ty = -0.5 * lBy * (lBy - 1) * Sym + beta * (2 * lBy + 1) * Sy - 2.0 * b2 * Syp;
    const double Tz = -0.5 * lBz * (lBz - 1) * Szm + beta * (2 * lBz + 1) * Sz - 2.0 * b2 * Szp;

    return {Sx * Sy * Sz, Tx * Sy * Sz + Sx * Ty * Sz + Sx * Sy * Tz};
}

// dV_μν^{C}/dC_{x,y,z} for one primitive pair. The Boys values and the V
// VRR are shared by the three directions; only the dVRR and HRR run per
// direction. Returns values without -Z or coeff_product (caller applies those).
static std::array<double, 3> _os_nuclear_primitive_dC(
    const HartreeFock::PrimitivePair &pp,
    const int lAx, const int lAy, const int lAz,
    const int lBx, const int lBy, const int lBz,
    const double ABx, const double ABy, const double ABz,
    const Eigen::Vector3d &nuc_pos)
{
    const int L = lAx + lAy + lAz + lBx + lBy + lBz;
    const int lx_max = lAx + lBx, ly_max = lAy + lBy, lz_max = lAz + lBz;

    const double pC[3] = {pp.center[0] - nuc_pos[0], pp.center[1] - nuc_pos[1], pp.center[2] - nuc_pos[2]};
    const double pCx = pC[0], pCy = pC[1], pCz = pC[2];
    const double T = pp.zeta * (pCx * pCx + pCy * pCy + pCz * pCz);

    const double nuc_pref = pp.prefactor * 2.0 * std::sqrt(pp.zeta / std::numbers::pi);
    const double pAx = pp.pA[0], pAy = pp.pA[1], pAz = pp.pA[2];
    const double hiz = pp.inv_zeta * 0.5;

    auto &V = _nuc_vrr_d;
    auto &dV = _nuc_dvrr_d;

    double F[MMAX_NUC_D];
    for (int m = 0; m <= L + 2; m++)
        F[m] = nuc_pref * HartreeFock::Lookup::boys(m, T);

    // V VRR (m up to L+1, read at m+1 by the dVRR).
    const int mclr = L + 3;
    for (int ix = 0; ix <= lx_max; ix++)
        for (int iy = 0; iy <= ly_max; iy++)
            for (int iz = 0; iz <= lz_max; iz++)
                for (int m = 0; m < mclr; m++)
                    V[ix][iy][iz][m] = 0.0;
    for (int m = 0; m <= L + 2; m++)
        V[0][0][0][m] = F[m];
    for (int ix = 1; ix <= lx_max; ix++)
        for (int m = 0; m <= L + 1 - ix; m++)
        {
            V[ix][0][0][m] = pAx * V[ix - 1][0][0][m] - pCx * V[ix - 1][0][0][m + 1];
            if (ix > 1)
                V[ix][0][0][m] += (ix - 1) * hiz * (V[ix - 2][0][0][m] - V[ix - 2][0][0][m + 1]);
        }
    for (int ix = 0; ix <= lx_max; ix++)
        for (int iy = 1; iy <= ly_max; iy++)
            for (int m = 0; m <= L + 1 - ix - iy; m++)
            {
                V[ix][iy][0][m] = pAy * V[ix][iy - 1][0][m] - pCy * V[ix][iy - 1][0][m + 1];
                if (iy > 1)
                    V[ix][iy][0][m] += (iy - 1) * hiz * (V[ix][iy - 2][0][m] - V[ix][iy - 2][0][m + 1]);
            }
    for (int ix = 0; ix <= lx_max; ix++)
        for (int iy = 0; iy <= ly_max; iy++)
            for (int iz = 1; iz <= lz_max; iz++)
                for (int m = 0; m <= L + 1 - ix - iy - iz; m++)
                {
                    V[ix][iy][iz][m] = pAz * V[ix][iy][iz - 1][m] - pCz * V[ix][iy][iz - 1][m + 1];
                    if (iz > 1)
                        V[ix][iy][iz][m] += (iz - 1) * hiz * (V[ix][iy][iz - 2][m] - V[ix][iy][iz - 2][m + 1]);
                }

    std::array<double, 3> out{};
    for (int direction = 0; direction < 3; ++direction)
    {
        const double PC_dir = pC[direction];
        for (int ix = 0; ix <= lx_max; ix++)
            for (int iy = 0; iy <= ly_max; iy++)
                for (int iz = 0; iz <= lz_max; iz++)
                    for (int m = 0; m < mclr; m++)
                        dV[ix][iy][iz][m] = 0.0;

        // dVRR base case: 2*zeta*PC_dir * F_{m+1}
        for (int m = 0; m <= L + 1; m++)
            dV[0][0][0][m] = 2.0 * pp.zeta * PC_dir * F[m + 1];

        for (int ix = 1; ix <= lx_max; ix++)
            for (int m = 0; m <= L - ix; m++)
            {
                dV[ix][0][0][m] = pAx * dV[ix - 1][0][0][m] - pCx * dV[ix - 1][0][0][m + 1];
                if (direction == 0)
                    dV[ix][0][0][m] += V[ix - 1][0][0][m + 1];
                if (ix > 1)
                    dV[ix][0][0][m] += (ix - 1) * hiz * (dV[ix - 2][0][0][m] - dV[ix - 2][0][0][m + 1]);
            }
        for (int ix = 0; ix <= lx_max; ix++)
            for (int iy = 1; iy <= ly_max; iy++)
            {
                const int mmax = L - ix - iy;
                for (int m = 0; m <= mmax; m++)
                {
                    dV[ix][iy][0][m] = pAy * dV[ix][iy - 1][0][m] - pCy * dV[ix][iy - 1][0][m + 1];
                    if (direction == 1)
                        dV[ix][iy][0][m] += V[ix][iy - 1][0][m + 1];
                    if (iy > 1)
                        dV[ix][iy][0][m] += (iy - 1) * hiz * (dV[ix][iy - 2][0][m] - dV[ix][iy - 2][0][m + 1]);
                }
            }
        for (int ix = 0; ix <= lx_max; ix++)
            for (int iy = 0; iy <= ly_max; iy++)
                for (int iz = 1; iz <= lz_max; iz++)
                {
                    const int mmax = L - ix - iy - iz;
                    for (int m = 0; m <= mmax; m++)
                    {
                        dV[ix][iy][iz][m] = pAz * dV[ix][iy][iz - 1][m] - pCz * dV[ix][iy][iz - 1][m + 1];
                        if (direction == 2)
                            dV[ix][iy][iz][m] += V[ix][iy][iz - 1][m + 1];
                        if (iz > 1)
                            dV[ix][iy][iz][m] += (iz - 1) * hiz * (dV[ix][iy][iz - 2][m] - dV[ix][iy][iz - 2][m + 1]);
                    }
                }

        // Extract m=0 slice of dV for HRR
        double dV0[VRR_DIM][VRR_DIM][VRR_DIM]; // [0, l*_max] written below, nothing else read
        for (int ix = 0; ix <= lx_max; ix++)
            for (int iy = 0; iy <= ly_max; iy++)
                for (int iz = 0; iz <= lz_max; iz++)
                    dV0[ix][iy][iz] = dV[ix][iy][iz][0];
        out[direction] = _nuclear_hrr(dV0, lAx, lAy, lAz, lBx, lBy, lBz, ABx, ABy, ABz);
    }
    return out;
}

// ─── Public: 1e GTO-centre derivatives ───────────────────────────────────────
//
// AM shift rule: ∂φ(α,lA,A)/∂A_q = +2α φ(lA+ê_q) − lA_q φ(lA−ê_q)
// Returns {dS/dAx, dS/dAy, dS/dAz, dT/dAx, dT/dAy, dT/dAz}
std::array<double, 6> HartreeFock::ObaraSaika::_compute_1e_deriv_A(
    const HartreeFock::ShellPair &sp)
{
    const int lAx = sp.A._cartesian[0], lAy = sp.A._cartesian[1], lAz = sp.A._cartesian[2];
    const int lBx = sp.B._cartesian[0], lBy = sp.B._cartesian[1], lBz = sp.B._cartesian[2];

    std::array<double, 6> result{};

    for (int q = 0; q < 3; ++q)
    {
        const int lAq = sp.A._cartesian[q];
        double dS = 0.0, dT = 0.0;

        for (const auto &pp : sp.primitive_pairs)
        {
            const double hiz = pp.inv_zeta * 0.5;
            const double w = pp.prefactor * pp.coeff_product;
            const double w2al = 2.0 * pp.alpha * w;

            // +1 shift: 2α * raw_st(lA+ê_q, lB)
            const int axp = lAx + (q == 0), ayp = lAy + (q == 1), azp = lAz + (q == 2);
            auto [Sp, Tp] = _st_raw(hiz, pp.pA, pp.pB, pp.beta, axp, ayp, azp, lBx, lBy, lBz);
            dS += w2al * Sp;
            dT += w2al * Tp;

            // -1 shift: lAq * raw_st(lA-ê_q, lB)
            if (lAq > 0)
            {
                const int axm = lAx - (q == 0), aym = lAy - (q == 1), azm = lAz - (q == 2);
                auto [Sm, Tm] = _st_raw(hiz, pp.pA, pp.pB, pp.beta, axm, aym, azm, lBx, lBy, lBz);
                dS -= static_cast<double>(lAq) * w * Sm;
                dT -= static_cast<double>(lAq) * w * Tm;
            }
        }
        result[q] = dS;
        result[q + 3] = dT;
    }
    return result;
}

// ─── Public: nuclear-attraction GTO-centre derivative ────────────────────────
//
// Returns {dV/dAx, dV/dAy, dV/dAz} summed over all nuclei (AM shift rule).
std::array<double, 3> HartreeFock::ObaraSaika::_compute_nuclear_deriv_A_elem(
    const HartreeFock::ShellPair &sp,
    const HartreeFock::Molecule &mol)
{
    const int lAx = sp.A._cartesian[0], lAy = sp.A._cartesian[1], lAz = sp.A._cartesian[2];
    const int lBx = sp.B._cartesian[0], lBy = sp.B._cartesian[1], lBz = sp.B._cartesian[2];
    const double ABx = sp.R[0], ABy = sp.R[1], ABz = sp.R[2];

    std::array<double, 3> result{};
    for (int q = 0; q < 3; ++q)
    {
        const int lAq = sp.A._cartesian[q];
        double dV = 0.0;

        for (std::size_t a = 0; a < mol.natoms; ++a)
        {
            const double Z = mol.nuclear_charge(a);
            const Eigen::Vector3d C(mol._standard(a, 0),
                                    mol._standard(a, 1),
                                    mol._standard(a, 2));

            for (const auto &pp : sp.primitive_pairs)
            {
                const double w = pp.coeff_product;
                const double w2al = 2.0 * pp.alpha * w;

                {
                    const int axp = lAx + (q == 0), ayp = lAy + (q == 1), azp = lAz + (q == 2);
                    double Vp = _os_nuclear_primitive(pp, axp, ayp, azp,
                                                      lBx, lBy, lBz, ABx, ABy, ABz, C);
                    dV -= Z * w2al * Vp;
                }
                if (lAq > 0)
                {
                    const int axm = lAx - (q == 0), aym = lAy - (q == 1), azm = lAz - (q == 2);
                    double Vm = _os_nuclear_primitive(pp, axm, aym, azm,
                                                      lBx, lBy, lBz, ABx, ABy, ABz, C);
                    dV += Z * static_cast<double>(lAq) * w * Vm;
                }
            }
        }
        result[q] = dV;
    }
    return result;
}

// ─── Public: nuclear-position derivative dV/dC ───────────────────────────────
//
// Returns contracted dV_μν/dC_{direction} for one nucleus at C with charge Z.
double HartreeFock::ObaraSaika::_compute_nuclear_deriv_C_elem(
    const HartreeFock::ShellPair &sp,
    const Eigen::Vector3d &C, const double Z, const int direction)
{
    return _compute_nuclear_deriv_C_xyz(sp, C, Z)[direction];
}

std::array<double, 3> HartreeFock::ObaraSaika::_compute_nuclear_deriv_C_xyz(
    const HartreeFock::ShellPair &sp,
    const Eigen::Vector3d &C, const double Z)
{
    const int lAx = sp.A._cartesian[0], lAy = sp.A._cartesian[1], lAz = sp.A._cartesian[2];
    const int lBx = sp.B._cartesian[0], lBy = sp.B._cartesian[1], lBz = sp.B._cartesian[2];
    const double ABx = sp.R[0], ABy = sp.R[1], ABz = sp.R[2];

    std::array<double, 3> dV{};
    for (const auto &pp : sp.primitive_pairs)
    {
        const auto dv = _os_nuclear_primitive_dC(pp, lAx, lAy, lAz, lBx, lBy, lBz,
                                                 ABx, ABy, ABz, C);
        for (int q = 0; q < 3; ++q)
            dV[q] += pp.coeff_product * dv[q];
    }
    for (double &d : dV)
        d *= -Z; // -Z factor (V includes nuclear charge sign)
    return dV;
}

// ─── 1e second derivatives (docs/ANALYTIC_HESSIAN.md step 5) ───────────
//
// The AM shift rule, D_q φ_a = 2ζ φ_{a+q} − a_q φ_{a−q} (ζ the primitive's
// exponent), applied twice. Shifts commute, so the order does not matter.

namespace
{
    struct Shifted
    {
        double coef;
        std::array<int, 3> l;
    };

    // D_q on a primitive with angular momentum l and exponent ζ: one or two terms.
    inline int shift_terms(const std::array<int, 3> &l, int q, double zeta, Shifted out[2])
    {
        std::array<int, 3> up = l;
        ++up[q];
        out[0] = {2.0 * zeta, up};
        if (l[q] == 0)
            return 1;
        std::array<int, 3> dn = l;
        --dn[q];
        out[1] = {-static_cast<double>(l[q]), dn};
        return 2;
    }

    // D_p D_q on one primitive: up to four terms.
    inline int shift2_terms(const std::array<int, 3> &l, int p, int q, double zeta, Shifted out[4])
    {
        Shifted first[2], second[2];
        const int n1 = shift_terms(l, q, zeta, first);
        int n = 0;
        for (int a = 0; a < n1; ++a)
        {
            const int n2 = shift_terms(first[a].l, p, zeta, second);
            for (int b = 0; b < n2; ++b)
                out[n++] = {first[a].coef * second[b].coef, second[b].l};
        }
        return n;
    }
} // namespace

std::array<double, 18> HartreeFock::ObaraSaika::_compute_1e_deriv2_AA(const HartreeFock::ShellPair &sp)
{
    const std::array<int, 3> lA = {sp.A._cartesian[0], sp.A._cartesian[1], sp.A._cartesian[2]};
    const std::array<int, 3> lB = {sp.B._cartesian[0], sp.B._cartesian[1], sp.B._cartesian[2]};
    std::array<double, 18> out{};
    for (const auto &pp : sp.primitive_pairs)
    {
        const double hiz = pp.inv_zeta * 0.5;
        const double w = pp.prefactor * pp.coeff_product;
        for (int p = 0; p < 3; ++p)
            for (int q = p; q < 3; ++q)
            {
                Shifted t[4];
                const int n = shift2_terms(lA, p, q, pp.alpha, t);
                double S = 0.0, T = 0.0;
                for (int k = 0; k < n; ++k)
                {
                    auto [s, tk] = _st_raw(hiz, pp.pA, pp.pB, pp.beta, t[k].l[0], t[k].l[1], t[k].l[2],
                                           lB[0], lB[1], lB[2]);
                    S += t[k].coef * s;
                    T += t[k].coef * tk;
                }
                out[3 * p + q] += w * S;
                out[9 + 3 * p + q] += w * T;
            }
    }
    for (int p = 0; p < 3; ++p)
        for (int q = 0; q < p; ++q)
            out[3 * p + q] = out[3 * q + p], out[9 + 3 * p + q] = out[9 + 3 * q + p];
    return out;
}

std::array<double, 27> HartreeFock::ObaraSaika::_compute_nuclear_deriv2(
    const HartreeFock::ShellPair &sp, const Eigen::Vector3d &C, double Z)
{
    const std::array<int, 3> lA = {sp.A._cartesian[0], sp.A._cartesian[1], sp.A._cartesian[2]};
    const std::array<int, 3> lB = {sp.B._cartesian[0], sp.B._cartesian[1], sp.B._cartesian[2]};
    const double ABx = sp.R[0], ABy = sp.R[1], ABz = sp.R[2];
    std::array<double, 27> out{}; // AA[9], AB[9], BB[9]
    const auto V = [&](const HartreeFock::PrimitivePair &pp, const std::array<int, 3> &a, const std::array<int, 3> &b)
    { return _os_nuclear_primitive(pp, a[0], a[1], a[2], b[0], b[1], b[2], ABx, ABy, ABz, C); };
    for (const auto &pp : sp.primitive_pairs)
    {
        const double w = -Z * pp.coeff_product; // V carries −Z, as the first derivatives
        for (int p = 0; p < 3; ++p)
            for (int q = 0; q < 3; ++q)
            {
                if (q >= p)
                {
                    Shifted t[4];
                    int n = shift2_terms(lA, p, q, pp.alpha, t);
                    double aa = 0.0;
                    for (int k = 0; k < n; ++k)
                        aa += t[k].coef * V(pp, t[k].l, lB);
                    out[3 * p + q] += w * aa;
                    n = shift2_terms(lB, p, q, pp.beta, t);
                    double bb = 0.0;
                    for (int k = 0; k < n; ++k)
                        bb += t[k].coef * V(pp, lA, t[k].l);
                    out[18 + 3 * p + q] += w * bb;
                }
                Shifted ta[2], tb[2];
                const int na = shift_terms(lA, p, pp.alpha, ta);
                const int nb = shift_terms(lB, q, pp.beta, tb);
                double ab = 0.0;
                for (int i = 0; i < na; ++i)
                    for (int j = 0; j < nb; ++j)
                        ab += ta[i].coef * tb[j].coef * V(pp, ta[i].l, tb[j].l);
                out[9 + 3 * p + q] += w * ab;
            }
    }
    for (int p = 0; p < 3; ++p)
        for (int q = 0; q < p; ++q)
            out[3 * p + q] = out[3 * q + p], out[18 + 3 * p + q] = out[18 + 3 * q + p];
    return out;
}

HartreeFock::ObaraSaika::OneElectronFirstDerivatives HartreeFock::ObaraSaika::_compute_1e_first_derivatives(
    const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t nbasis,
    const HartreeFock::Molecule &mol, const std::vector<int> &ao_atom)
{
    const std::size_t ncoord = 3 * mol.natoms;
    OneElectronFirstDerivatives d;
    d.S.assign(ncoord, Eigen::MatrixXd::Zero(nbasis, nbasis));
    d.h.assign(ncoord, Eigen::MatrixXd::Zero(nbasis, nbasis));
    // Every (i, j) writes only its own two elements, so pairs thread freely.
#pragma omp parallel for schedule(dynamic, 16)
    for (std::size_t k = 0; k < shell_pairs.size(); ++k)
    {
        const auto &sp = shell_pairs[k];
        const std::size_t i = sp.A._index, j = sp.B._index;
        const int ai = ao_atom[i], aj = ao_atom[j];
        const HartreeFock::ShellPair swapped(sp.B, sp.A);
        // S and T depend on A − B only: ∂_B = −∂_A.
        const auto dST = _compute_1e_deriv_A(sp);
        const auto dVi = _compute_nuclear_deriv_A_elem(sp, mol);
        const auto dVj = _compute_nuclear_deriv_A_elem(swapped, mol);
        const auto put = [&](std::size_t x, double s, double h)
        {
            d.S[x](i, j) += s, d.h[x](i, j) += h;
            if (i != j)
                d.S[x](j, i) += s, d.h[x](j, i) += h;
        };
        for (int q = 0; q < 3; ++q)
        {
            put(3 * ai + q, dST[q], dST[q + 3] + dVi[q]);
            put(3 * aj + q, -dST[q], -dST[q + 3] + dVj[q]);
        }
        for (std::size_t n = 0; n < mol.natoms; ++n)
        {
            const Eigen::Vector3d C = mol._standard.row(static_cast<Eigen::Index>(n)).transpose();
            const auto dVc = _compute_nuclear_deriv_C_xyz(sp, C, mol.nuclear_charge(n));
            for (int q = 0; q < 3; ++q)
                put(3 * n + q, 0.0, dVc[q]);
        }
    }
    return d;
}

Eigen::MatrixXd HartreeFock::ObaraSaika::_compute_1e_hessian(
    const std::vector<HartreeFock::ShellPair> &shell_pairs, const HartreeFock::Molecule &mol,
    const std::vector<int> &ao_atom, const Eigen::MatrixXd &P, const Eigen::MatrixXd &W)
{
    const Eigen::Index ncoord = static_cast<Eigen::Index>(3 * mol.natoms);
    // Fixed bins summed in order: independent of the thread count.
    constexpr std::size_t kBins = 64;
    std::vector<Eigen::MatrixXd> bins(kBins, Eigen::MatrixXd::Zero(ncoord, ncoord));
#pragma omp parallel for schedule(dynamic)
    for (std::size_t bin = 0; bin < kBins; ++bin)
    {
        Eigen::MatrixXd &H = bins[bin];
        const auto add = [&](Eigen::Index a, Eigen::Index b, const Eigen::Matrix3d &M)
        { H.block<3, 3>(3 * a, 3 * b) += M; };
        for (std::size_t k = bin; k < shell_pairs.size(); k += kBins)
        {
            const auto &sp = shell_pairs[k];
            const std::size_t i = sp.A._index, j = sp.B._index;
            const Eigen::Index ai = ao_atom[i], aj = ao_atom[j];
            // Upper-triangle pairs stand for (i, j) and (j, i); P, W, h^{xy}
            // and S^{xy} are symmetric in (i, j).
            const double f = i == j ? 1.0 : 2.0;
            const double pij = f * 0.5 * (P(i, j) + P(j, i)), wij = f * 0.5 * (W(i, j) + W(j, i));

            // S and T: only the AA block; AB = −AA, BB = AA.
            const auto st = _compute_1e_deriv2_AA(sp);
            Eigen::Matrix3d M;
            for (int p = 0; p < 3; ++p)
                for (int q = 0; q < 3; ++q)
                    M(p, q) = pij * st[9 + 3 * p + q] - wij * st[3 * p + q];
            add(ai, ai, M), add(aj, aj, M), add(ai, aj, -M), add(aj, ai, -M);

            // V per nucleus n: ∂_C = −(∂_A + ∂_B).
            for (std::size_t n = 0; n < mol.natoms; ++n)
            {
                const Eigen::Vector3d C = mol._standard.row(static_cast<Eigen::Index>(n)).transpose();
                const auto v = _compute_nuclear_deriv2(sp, C, mol.nuclear_charge(n));
                Eigen::Matrix3d AA, AB, BB;
                for (int p = 0; p < 3; ++p)
                    for (int q = 0; q < 3; ++q)
                    {
                        AA(p, q) = pij * v[3 * p + q];
                        AB(p, q) = pij * v[9 + 3 * p + q];
                        BB(p, q) = pij * v[18 + 3 * p + q];
                    }
                const Eigen::Matrix3d AC = -(AA + AB), BC = -(AB.transpose() + BB);
                const Eigen::Matrix3d CC = AA + AB + AB.transpose() + BB;
                const Eigen::Index c = static_cast<Eigen::Index>(n);
                add(ai, ai, AA), add(ai, aj, AB), add(aj, ai, AB.transpose()), add(aj, aj, BB);
                add(ai, c, AC), add(c, ai, AC.transpose()), add(aj, c, BC), add(c, aj, BC.transpose());
                add(c, c, CC);
            }
        }
    }
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(ncoord, ncoord);
    for (const auto &b : bins)
        H += b;
    return H;
}

// ─── ERI second derivatives (docs/ANALYTIC_HESSIAN.md step 6) ──────────

std::array<double, 81> HartreeFock::ObaraSaika::_compute_eri_deriv2_elem(
    const HartreeFock::ShellPair &spAB, const HartreeFock::ShellPair &spCD, HartreeFock::ERIKernel kernel,
    double omega)
{
    using L4 = std::array<std::array<int, 3>, 4>;
    const L4 l = {{{spAB.A._cartesian[0], spAB.A._cartesian[1], spAB.A._cartesian[2]},
                   {spAB.B._cartesian[0], spAB.B._cartesian[1], spAB.B._cartesian[2]},
                   {spCD.A._cartesian[0], spCD.A._cartesian[1], spCD.A._cartesian[2]},
                   {spCD.B._cartesian[0], spCD.B._cartesian[1], spCD.B._cartesian[2]}}};
    const double ABx = spAB.R[0], ABy = spAB.R[1], ABz = spAB.R[2];
    const double CDx = spCD.R[0], CDy = spCD.R[1], CDz = spCD.R[2];
    std::array<double, 81> out{};
    // ponytail: correctness first, up to 4 primitive ERIs per (i, j) entry
    // and no reuse of repeated shifted tuples; a block kernel replaces it as
    // the gradient's did (docs/GRADIENT_INTEGRAL_PERFORMANCE.md).
    for (const auto &ppAB : spAB.primitive_pairs)
        for (const auto &ppCD : spCD.primitive_pairs)
        {
            const double zeta[3] = {ppAB.alpha, ppAB.beta, ppCD.alpha};
            const double w = ppAB.coeff_product * ppCD.coeff_product;
            // The primitive evaluates Coulomb and erf; erfc is full − erf.
            const auto prim = [&](const L4 &L, HartreeFock::ERIKernel k, double w)
            {
                return _os_eri_primitive(ppAB, ppCD, L[0][0], L[0][1], L[0][2], L[1][0], L[1][1], L[1][2],
                                         L[2][0], L[2][1], L[2][2], L[3][0], L[3][1], L[3][2], ABx, ABy, ABz,
                                         CDx, CDy, CDz, k, w);
            };
            const auto eri = [&](const L4 &L)
            {
                if (kernel != HartreeFock::ERIKernel::ShortRange)
                    return prim(L, kernel, omega);
                return prim(L, HartreeFock::ERIKernel::Coulomb, 0.0) -
                       prim(L, HartreeFock::ERIKernel::LongRange, omega);
            };
            for (int i = 0; i < 9; ++i)
                for (int j = i; j < 9; ++j)
                {
                    const int ci = i / 3, p = i % 3, cj = j / 3, q = j % 3;
                    double v = 0.0;
                    if (ci == cj)
                    {
                        Shifted t[4];
                        const int n = shift2_terms(l[ci], p, q, zeta[ci], t);
                        for (int k = 0; k < n; ++k)
                        {
                            L4 L = l;
                            L[ci] = t[k].l;
                            v += t[k].coef * eri(L);
                        }
                    }
                    else
                    {
                        Shifted a[2], b[2];
                        const int na = shift_terms(l[ci], p, zeta[ci], a);
                        const int nb = shift_terms(l[cj], q, zeta[cj], b);
                        for (int x = 0; x < na; ++x)
                            for (int y = 0; y < nb; ++y)
                            {
                                L4 L = l;
                                L[ci] = a[x].l;
                                L[cj] = b[y].l;
                                v += a[x].coef * b[y].coef * eri(L);
                            }
                    }
                    out[9 * i + j] += w * v;
                }
        }
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < i; ++j)
            out[9 * i + j] = out[9 * j + i];
    return out;
}

namespace
{
// ¼ Σ Γ ∂²(pq|rs) for any two-particle density Γ(i, j, k, l): the traversal
// both _compute_eri_hessian overloads share (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md
// step 1.1), as accumulate_block_eri_gradient serves every gradient's Γ.
template <typename GammaFn>
Eigen::MatrixXd eri_hessian_from_gamma(
    const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
    const std::vector<int> &ao_atom, std::size_t nb, const GammaFn &gamma, double tol_eri,
    HartreeFock::ERIKernel eri_kernel, double omega)
{
    // The Coulomb Schwarz bound also bounds the erfc and erf integrals.
    using HartreeFock::Integrals::BlockEriRequest;
    using HartreeFock::ObaraSaika::_compute_eri_deriv2_elem;
    using HartreeFock::ObaraSaika::_contracted_eri_elem;
    const Eigen::Index ncoord = static_cast<Eigen::Index>(3 * natoms);
    // Γ summed over the (ij), (kl) index swaps, as the gradient's
    // pair_permuted_gamma (src/gradient/two_electron_gradient.h).
    const auto pair_gamma = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l)
    {
        double g = gamma(i, j, k, l);
        if (k != l)
            g += gamma(i, j, l, k);
        if (i != j)
            g += gamma(j, i, k, l);
        if (i != j && k != l)
            g += gamma(j, i, l, k);
        return g;
    };

    // AO Schwarz table, shell groups, first-component pairs and component
    // norm ratios: the gradient's block traversal
    // (accumulate_block_eri_gradient), which visits exactly the AO quartets
    // of the per-pair loop (unordered pairs i <= j, k <= l, each unordered
    // pair of pairs once).
    Eigen::MatrixXd Qs = Eigen::MatrixXd::Zero(nb, nb);
    std::vector<const HartreeFock::ShellPair *> pair_of(nb * nb, nullptr);
    const std::size_t nsp_h = shell_pairs.size();
#pragma omp parallel for schedule(dynamic, 16)
    for (std::size_t idx = 0; idx < nsp_h; ++idx)
    {
        const auto &sp = shell_pairs[idx];
        const std::size_t i = sp.A._index, j = sp.B._index;
        pair_of[i * nb + j] = &sp;
        const double v = std::sqrt(std::abs(_contracted_eri_elem(
            sp, sp, sp.A._cartesian[0], sp.A._cartesian[1], sp.A._cartesian[2], sp.B._cartesian[0],
            sp.B._cartesian[1], sp.B._cartesian[2], sp.A._cartesian[0], sp.A._cartesian[1], sp.A._cartesian[2],
            sp.B._cartesian[0], sp.B._cartesian[1], sp.B._cartesian[2])));
        Qs(i, j) = Qs(j, i) = v;
    }
    std::vector<const HartreeFock::ContractedView *> views;
    const auto groups = HartreeFock::Integrals::fused_shell_groups(shell_pairs, nb, views);
    const std::size_t ng = groups.size();
    std::vector<int> group_L(ng);
    std::vector<double> norm_ratio(nb, 1.0);
    for (std::size_t g = 0; g < ng; ++g)
    {
        const auto &first = *views[groups[g].first_ao];
        group_L[g] = first._cartesian[0] + first._cartesian[1] + first._cartesian[2];
        for (std::size_t c = 0; c < groups[g].n_components; ++c)
            norm_ratio[groups[g].first_ao + c] = views[groups[g].first_ao + c]->_component_norm / first._component_norm;
    }
    struct GroupPair
    {
        std::size_t a, b;
        double qmax;
    };
    std::vector<GroupPair> gpairs;
    for (std::size_t a = 0; a < ng; ++a)
        for (std::size_t b = a; b < ng; ++b)
            gpairs.push_back({a, b,
                              Qs.block(groups[a].first_ao, groups[b].first_ao, groups[a].n_components,
                                       groups[b].n_components)
                                  .maxCoeff()});
    const std::size_t ngp = gpairs.size();

    // Direct 12x12 translational completion: D = -(A + B + C), replacing the
    // 6-deep 1296-iteration loop with ~144 flops.
    const auto scatter = [&](Eigen::MatrixXd &H, const std::array<double, 81> &M, const int (&atom)[4], double fac)
    {
        double F[12][12];
        for (int r = 0; r < 9; ++r)
        {
            const double *mr = &M[static_cast<std::size_t>(9 * r)];
            for (int c = 0; c < 9; ++c)
                F[r][c] = mr[c];
            F[r][9] = -(mr[0] + mr[3] + mr[6]);
            F[r][10] = -(mr[1] + mr[4] + mr[7]);
            F[r][11] = -(mr[2] + mr[5] + mr[8]);
        }
        for (int s = 0; s < 3; ++s)
            for (int c = 0; c < 12; ++c)
                F[9 + s][c] = -(F[s][c] + F[3 + s][c] + F[6 + s][c]);
        for (int X = 0; X < 4; ++X)
        {
            const int rx = 3 * atom[X];
            const int fx = 3 * X;
            for (int Y = 0; Y < 4; ++Y)
            {
                const int cy = 3 * atom[Y];
                const int fy = 3 * Y;
                for (int s = 0; s < 3; ++s)
                    for (int t = 0; t < 3; ++t)
                        H(rx + s, cy + t) += fac * F[fx + s][fy + t];
            }
        }
    };

    constexpr std::size_t kBins = 64;
    std::vector<Eigen::MatrixXd> bins(kBins, Eigen::MatrixXd::Zero(ncoord, ncoord));
    // Under MPI each rank takes a round-robin share of the bra group pairs and
    // one reduction sums the result (step 10); serial: every pair.
    const HartreeFock::Mpi::Stripe stripe;
#pragma omp parallel
    {
        HartreeFock::Integrals::HgpDeriv2BlockKernel kernel;
        kernel.allow_attenuated = true;
        BlockEriRequest r;
        r.norm_ratio = norm_ratio.data();
        r.kernel = eri_kernel;
        r.omega = omega;
        std::array<double, 81> M{};
#pragma omp for schedule(dynamic, 1)
        for (std::size_t bin = 0; bin < kBins; ++bin)
        {
            Eigen::MatrixXd &H = bins[bin];
            for (std::size_t Pp = bin; Pp < ngp; Pp += kBins)
                for (std::size_t Qp = Pp; Qp < ngp && stripe.owns(Pp); ++Qp)
                {
                    if (gpairs[Pp].qmax * gpairs[Qp].qmax < tol_eri)
                        continue;
                    const std::size_t s4[4] = {gpairs[Pp].a, gpairs[Pp].b, gpairs[Qp].a, gpairs[Qp].b};
                    // Exact translational invariance: 1-center quartets have identically zero derivatives.
                    const int a0 = ao_atom[groups[s4[0]].first_ao];
                    if (a0 == ao_atom[groups[s4[1]].first_ao] &&
                        a0 == ao_atom[groups[s4[2]].first_ao] &&
                        a0 == ao_atom[groups[s4[3]].first_ao])
                        continue;
                    r.ab = pair_of[groups[s4[0]].first_ao * nb + groups[s4[1]].first_ao];
                    r.cd = pair_of[groups[s4[2]].first_ao * nb + groups[s4[3]].first_ao];
                    for (int s = 0; s < 4; ++s)
                    {
                        r.views[s] = &views[groups[s4[s]].first_ao];
                        r.n[s] = groups[s4[s]].n_components;
                        r.L[s] = group_L[s4[s]];
                    }
                    bool prepared = false, block_ok = false;
                    for (std::size_t ca = 0; ca < r.n[0]; ++ca)
                        for (std::size_t cb = 0; cb < r.n[1]; ++cb)
                        {
                            const std::size_t i = groups[s4[0]].first_ao + ca;
                            const std::size_t j = groups[s4[1]].first_ao + cb;
                            if (i > j)
                                continue;
                            for (std::size_t cc = 0; cc < r.n[2]; ++cc)
                                for (std::size_t cd = 0; cd < r.n[3]; ++cd)
                                {
                                    const std::size_t k = groups[s4[2]].first_ao + cc;
                                    const std::size_t l = groups[s4[3]].first_ao + cd;
                                    if (k > l || (Pp == Qp && i * nb + j > k * nb + l))
                                        continue;
                                    if (Qs(i, j) * Qs(k, l) < tol_eri)
                                        continue;
                                    double g = pair_gamma(i, j, k, l);
                                    if (i != k || j != l)
                                        g += pair_gamma(k, l, i, j);
                                    if (std::abs(g) < 1e-14)
                                        continue;
                                    if (!prepared)
                                    {
                                        block_ok = kernel.prepare(r);
                                        prepared = true;
                                    }
                                    if (block_ok)
                                        kernel.deriv2(ca, cb, cc, cd, M);
                                    else
                                        M = _compute_eri_deriv2_elem(*pair_of[i * nb + j], *pair_of[k * nb + l],
                                                                     eri_kernel, omega);
                                    const int atom[4] = {ao_atom[i], ao_atom[j], ao_atom[k], ao_atom[l]};
                                    scatter(H, M, atom, 0.25 * g);
                                }
                        }
                }
        }
    }
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(ncoord, ncoord);
    for (const auto &b : bins)
        H += b;
    HartreeFock::Mpi::allreduce_inplace(H.data(), static_cast<std::size_t>(H.size()));
    return H;
}
} // namespace

Eigen::MatrixXd HartreeFock::ObaraSaika::_compute_eri_hessian(
    const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
    const std::vector<int> &ao_atom, const Eigen::MatrixXd &P, double exchange_scale, double tol_eri,
    HartreeFock::ERIKernel kernel, double omega)
{
    const double cj = kernel == HartreeFock::ERIKernel::Coulomb ? 2.0 : 0.0;
    const auto gamma = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l)
    { return cj * P(i, j) * P(k, l) - exchange_scale * P(i, k) * P(j, l); };
    return eri_hessian_from_gamma(shell_pairs, natoms, ao_atom, static_cast<std::size_t>(P.rows()), gamma, tol_eri,
                                  kernel, omega);
}

Eigen::MatrixXd HartreeFock::ObaraSaika::_compute_eri_hessian(
    const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
    const std::vector<int> &ao_atom, const Eigen::MatrixXd &Pa, const Eigen::MatrixXd &Pb,
    double exchange_scale, double tol_eri, HartreeFock::ERIKernel kernel, double omega)
{
    // The UHF gradient's Γ (src/gradient/gradient.cpp), exchange scaled.
    const double cj = kernel == HartreeFock::ERIKernel::Coulomb ? 2.0 : 0.0;
    const auto gamma = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l)
    {
        return cj * (Pa(i, j) + Pb(i, j)) * (Pa(k, l) + Pb(k, l)) -
               2.0 * exchange_scale * (Pa(i, k) * Pa(j, l) + Pb(i, k) * Pb(j, l));
    };
    return eri_hessian_from_gamma(shell_pairs, natoms, ao_atom, static_cast<std::size_t>(Pa.rows()), gamma,
                                  tol_eri, kernel, omega);
}

// ─── Derivative Fock matrices (docs/ANALYTIC_HESSIAN.md step 7) ────────

std::vector<Eigen::MatrixXd> HartreeFock::ObaraSaika::_compute_derivative_fock(
    const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
    const std::vector<int> &ao_atom, const Eigen::MatrixXd &P, double exchange_scale, double tol_eri)
{
    return _compute_derivative_fock(shell_pairs, natoms, ao_atom, std::vector<const Eigen::MatrixXd *>{&P},
                                    exchange_scale, tol_eri);
}

std::vector<Eigen::MatrixXd> HartreeFock::ObaraSaika::_compute_derivative_fock(
    const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
    const std::vector<int> &ao_atom, const std::vector<const Eigen::MatrixXd *> &densities,
    double exchange_scale, double tol_eri)
{
    // G^x[P_m] = J^x[P_m] − ½ c K^x[P_m]: the RHF channel per density.
    std::vector<HartreeFock::Integrals::FockChannel> channel(densities.size());
    for (std::size_t m = 0; m < densities.size(); ++m)
        channel[m] = {densities[m], 1.0, densities[m], -0.5 * exchange_scale};
    return _compute_derivative_fock(shell_pairs, natoms, ao_atom, channel, tol_eri);
}

std::vector<Eigen::MatrixXd> HartreeFock::ObaraSaika::_compute_derivative_fock(
    const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
    const std::vector<int> &ao_atom, const std::vector<HartreeFock::Integrals::FockChannel> &channel,
    double tol_eri, HartreeFock::ERIKernel eri_kernel, double omega)
{
    using HartreeFock::Integrals::BlockEriRequest;
    using HartreeFock::Integrals::FockChannel;
    // One output per channel, cj J^x[Pj] + ck K^x[Pk], in raw orbit units;
    // output x·nd + m, so each coordinate's nd outputs are contiguous for the
    // accumulator. The accumulator walks the full orbit, so Pk may be
    // antisymmetric (K^x of an antisymmetric density, as fock_batch's raw K).
    const std::size_t nd = channel.size();
    const Eigen::MatrixXd &first = channel.front().Pj ? *channel.front().Pj : *channel.front().Pk;
    const std::size_t nb = static_cast<std::size_t>(first.rows());
    const std::size_t ncoord = 3 * natoms;

    Eigen::MatrixXd Qs = Eigen::MatrixXd::Zero(nb, nb);
    std::vector<const HartreeFock::ShellPair *> pair_of(nb * nb, nullptr);
    const std::size_t nsp_d = shell_pairs.size();
#pragma omp parallel for schedule(dynamic, 16)
    for (std::size_t idx = 0; idx < nsp_d; ++idx)
    {
        const auto &sp = shell_pairs[idx];
        const std::size_t i = sp.A._index, j = sp.B._index;
        pair_of[i * nb + j] = &sp;
        Qs(i, j) = Qs(j, i) = std::sqrt(std::abs(_contracted_eri_elem(
            sp, sp, sp.A._cartesian[0], sp.A._cartesian[1], sp.A._cartesian[2], sp.B._cartesian[0],
            sp.B._cartesian[1], sp.B._cartesian[2], sp.A._cartesian[0], sp.A._cartesian[1], sp.A._cartesian[2],
            sp.B._cartesian[0], sp.B._cartesian[1], sp.B._cartesian[2])));
    }
    std::vector<const HartreeFock::ContractedView *> views;
    const auto groups = HartreeFock::Integrals::fused_shell_groups(shell_pairs, nb, views);
    const std::size_t ng = groups.size();
    std::vector<int> group_L(ng);
    std::vector<double> norm_ratio(nb, 1.0);
    for (std::size_t g = 0; g < ng; ++g)
    {
        const auto &first = *views[groups[g].first_ao];
        group_L[g] = first._cartesian[0] + first._cartesian[1] + first._cartesian[2];
        for (std::size_t c = 0; c < groups[g].n_components; ++c)
            norm_ratio[groups[g].first_ao + c] = views[groups[g].first_ao + c]->_component_norm / first._component_norm;
    }
    struct GroupPair
    {
        std::size_t a, b;
        double qmax;
    };
    std::vector<GroupPair> gpairs;
    for (std::size_t a = 0; a < ng; ++a)
        for (std::size_t b = a; b < ng; ++b)
            gpairs.push_back({a, b,
                              Qs.block(groups[a].first_ao, groups[b].first_ao, groups[a].n_components,
                                       groups[b].n_components)
                                  .maxCoeff()});
    const std::size_t ngp = gpairs.size();

    // Fixed bins summed in bin order, each holding all 3N outputs.
    // ponytail: 64 bins, fewer once 64 x 3N x nb^2 doubles pass 256 MB (down
    // to 1, i.e. serial); an owner-computes split by atom would remove the
    // copies if large molecules need the threads.
    const std::size_t per_bin = sizeof(double) * nd * ncoord * nb * nb;
    const std::size_t n_bins = std::clamp<std::size_t>((std::size_t{256} << 20) / std::max<std::size_t>(per_bin, 1), 1, 64);
    std::vector<std::vector<Eigen::MatrixXd>> bins(
        n_bins, std::vector<Eigen::MatrixXd>(nd * ncoord, Eigen::MatrixXd::Zero(nb, nb)));
    const HartreeFock::Mpi::Stripe stripe; // bra group pairs over ranks, as the ERI Hessian
#pragma omp parallel
    {
        auto kernel = HartreeFock::Integrals::auto_deriv_kernel();
        kernel.second.allow_attenuated = true; // HGP takes erf/erfc; Rys declines them
        BlockEriRequest r;
        r.norm_ratio = norm_ratio.data();
        r.kernel = eri_kernel;
        r.omega = omega;
        std::array<double, 12> dI{};
#pragma omp for schedule(dynamic, 1)
        for (std::size_t bin = 0; bin < n_bins; ++bin)
        {
            std::vector<Eigen::MatrixXd> &G = bins[bin];
            for (std::size_t Pp = bin; Pp < ngp; Pp += n_bins)
                for (std::size_t Qp = Pp; Qp < ngp && stripe.owns(Pp); ++Qp)
                {
                    if (gpairs[Pp].qmax * gpairs[Qp].qmax < tol_eri)
                        continue;
                    const std::size_t s4[4] = {gpairs[Pp].a, gpairs[Pp].b, gpairs[Qp].a, gpairs[Qp].b};
                    // Exact translational invariance: 1-center quartets have identically zero derivatives.
                    const int a0 = ao_atom[groups[s4[0]].first_ao];
                    if (a0 == ao_atom[groups[s4[1]].first_ao] &&
                        a0 == ao_atom[groups[s4[2]].first_ao] &&
                        a0 == ao_atom[groups[s4[3]].first_ao])
                        continue;
                    r.ab = pair_of[groups[s4[0]].first_ao * nb + groups[s4[1]].first_ao];
                    r.cd = pair_of[groups[s4[2]].first_ao * nb + groups[s4[3]].first_ao];
                    for (int s = 0; s < 4; ++s)
                    {
                        r.views[s] = &views[groups[s4[s]].first_ao];
                        r.n[s] = groups[s4[s]].n_components;
                        r.L[s] = group_L[s4[s]];
                    }
                    bool prepared = false, block_ok = false;
                    for (std::size_t ca = 0; ca < r.n[0]; ++ca)
                        for (std::size_t cb = 0; cb < r.n[1]; ++cb)
                        {
                            const std::size_t i = groups[s4[0]].first_ao + ca;
                            const std::size_t j = groups[s4[1]].first_ao + cb;
                            if (i > j)
                                continue;
                            for (std::size_t cc = 0; cc < r.n[2]; ++cc)
                                for (std::size_t cd = 0; cd < r.n[3]; ++cd)
                                {
                                    const std::size_t k = groups[s4[2]].first_ao + cc;
                                    const std::size_t l = groups[s4[3]].first_ao + cd;
                                    if (k > l || (Pp == Qp && i * nb + j > k * nb + l))
                                        continue;
                                    if (Qs(i, j) * Qs(k, l) < tol_eri)
                                        continue;
                                    if (!prepared)
                                    {
                                        block_ok = kernel.prepare(r);
                                        prepared = true;
                                    }
                                    if (block_ok)
                                        kernel.deriv(ca, cb, cc, cd, dI);
                                    else
                                        dI = _compute_eri_deriv_elem(*pair_of[i * nb + j], *pair_of[k * nb + l],
                                                                     eri_kernel, omega);
                                    // Merge coincident atoms and compute distinct_eri_orbit ONCE
                                    // per quartet instead of up to 12 times.
                                    const int atom[4] = {ao_atom[i], ao_atom[j], ao_atom[k], ao_atom[l]};
                                    int uatom[4];
                                    double udI[4][3];
                                    int nu = 0;
                                    for (int X = 0; X < 4; ++X)
                                    {
                                        int found = -1;
                                        for (int u = 0; u < nu; ++u)
                                            if (uatom[u] == atom[X])
                                            {
                                                found = u;
                                                break;
                                            }
                                        if (found < 0)
                                        {
                                            found = nu++;
                                            uatom[found] = atom[X];
                                            udI[found][0] = udI[found][1] = udI[found][2] = 0.0;
                                        }
                                        udI[found][0] += dI[3 * X + 0];
                                        udI[found][1] += dI[3 * X + 1];
                                        udI[found][2] += dI[3 * X + 2];
                                    }
                                    std::array<std::array<std::size_t, 4>, 8> orbit;
                                    const std::size_t norb = HartreeFock::Integrals::distinct_eri_orbit(i, j, k, l, orbit);
                                    for (std::size_t m = 0; m < norb; ++m)
                                    {
                                        const std::size_t oa = orbit[m][0], ob = orbit[m][1];
                                        const std::size_t oc = orbit[m][2], od = orbit[m][3];
                                        for (std::size_t ch = 0; ch < nd; ++ch)
                                        {
                                            const FockChannel &fc = channel[ch];
                                            const double j_fac = fc.Pj ? fc.cj * (*fc.Pj)(oc, od) : 0.0;
                                            const double k_fac = fc.Pk ? fc.ck * (*fc.Pk)(ob, od) : 0.0;
                                            for (int u = 0; u < nu; ++u)
                                            {
                                                const std::size_t base = nd * static_cast<std::size_t>(3 * uatom[u]) + ch;
                                                for (int d = 0; d < 3; ++d)
                                                {
                                                    const double val = udI[u][d];
                                                    if (val == 0.0)
                                                        continue;
                                                    Eigen::MatrixXd &Gm = G[base + nd * static_cast<std::size_t>(d)];
                                                    if (fc.Pj)
                                                        Gm(oa, ob) += j_fac * val;
                                                    if (fc.Pk)
                                                        Gm(oa, oc) += k_fac * val;
                                                }
                                            }
                                        }
                                    }
                                }
                        }
                }
        }
    }
    std::vector<Eigen::MatrixXd> G(nd * ncoord, Eigen::MatrixXd::Zero(nb, nb));
    for (const auto &b : bins)
        for (std::size_t x = 0; x < nd * ncoord; ++x)
            G[x] += b[x];
    for (auto &g : G)
        HartreeFock::Mpi::allreduce_inplace(g.data(), static_cast<std::size_t>(g.size()));
    return G;
}

// ─── Public: ERI derivatives for one contracted (μν|λσ) quartet ──────────────
//
// AM shift rule applied to each of the four centres.
// result[cen*3 + dir], cen∈{0=A,1=B,2=C,3=D}, dir∈{0,1,2}
std::array<double, 12> HartreeFock::ObaraSaika::_compute_eri_deriv_elem(
    const HartreeFock::ShellPair &spAB,
    const HartreeFock::ShellPair &spCD,
    const HartreeFock::ERIKernel kernel,
    double omega)
{
    const int lAx = spAB.A._cartesian[0], lAy = spAB.A._cartesian[1], lAz = spAB.A._cartesian[2];
    const int lBx = spAB.B._cartesian[0], lBy = spAB.B._cartesian[1], lBz = spAB.B._cartesian[2];
    const int lCx = spCD.A._cartesian[0], lCy = spCD.A._cartesian[1], lCz = spCD.A._cartesian[2];
    const int lDx = spCD.B._cartesian[0], lDy = spCD.B._cartesian[1], lDz = spCD.B._cartesian[2];

    const double ABx = spAB.R[0], ABy = spAB.R[1], ABz = spAB.R[2];
    const double CDx = spCD.R[0], CDy = spCD.R[1], CDz = spCD.R[2];

    std::array<double, 12> result{};

    // We need per-primitive 2α weighting. Compute a weighted contracted ERI.
    // weighted_ceri_A(ax,ay,az,...) = Σ_{k,l,m,n} 2α_k * cAB_{kl} * cCD_{mn} * ERI_prim
    auto wceri_A = [&](int ax, int ay, int az, int bx, int by, int bz,
                       int cx, int cy, int cz, int dx, int dy, int dz) -> double
    {
        double eri = 0.0;
        for (const auto &ppAB : spAB.primitive_pairs)
            for (const auto &ppCD : spCD.primitive_pairs)
            {
                const auto primitive_value = [&]() -> double
                {
                    const double full = _os_eri_primitive(
                        ppAB, ppCD, ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz,
                        ABx, ABy, ABz, CDx, CDy, CDz,
                        HartreeFock::ERIKernel::Coulomb, 0.0);
                    if (kernel == HartreeFock::ERIKernel::Coulomb)
                        return full;

                    const double long_range = _os_eri_primitive(
                        ppAB, ppCD, ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz,
                        ABx, ABy, ABz, CDx, CDy, CDz,
                        HartreeFock::ERIKernel::LongRange, omega);
                    return kernel == HartreeFock::ERIKernel::LongRange
                               ? long_range
                               : (full - long_range);
                }();
                eri += (2.0 * ppAB.alpha) * ppAB.coeff_product * ppCD.coeff_product * primitive_value;
            }
        return eri;
    };

    auto wceri_B = [&](int ax, int ay, int az, int bx, int by, int bz,
                       int cx, int cy, int cz, int dx, int dy, int dz) -> double
    {
        double eri = 0.0;
        for (const auto &ppAB : spAB.primitive_pairs)
            for (const auto &ppCD : spCD.primitive_pairs)
            {
                const auto primitive_value = [&]() -> double
                {
                    const double full = _os_eri_primitive(
                        ppAB, ppCD, ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz,
                        ABx, ABy, ABz, CDx, CDy, CDz,
                        HartreeFock::ERIKernel::Coulomb, 0.0);
                    if (kernel == HartreeFock::ERIKernel::Coulomb)
                        return full;

                    const double long_range = _os_eri_primitive(
                        ppAB, ppCD, ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz,
                        ABx, ABy, ABz, CDx, CDy, CDz,
                        HartreeFock::ERIKernel::LongRange, omega);
                    return kernel == HartreeFock::ERIKernel::LongRange
                               ? long_range
                               : (full - long_range);
                }();
                eri += ppAB.coeff_product * (2.0 * ppAB.beta) * ppCD.coeff_product * primitive_value;
            }
        return eri;
    };

    auto wceri_C = [&](int ax, int ay, int az, int bx, int by, int bz,
                       int cx, int cy, int cz, int dx, int dy, int dz) -> double
    {
        double eri = 0.0;
        for (const auto &ppAB : spAB.primitive_pairs)
            for (const auto &ppCD : spCD.primitive_pairs)
            {
                const auto primitive_value = [&]() -> double
                {
                    const double full = _os_eri_primitive(
                        ppAB, ppCD, ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz,
                        ABx, ABy, ABz, CDx, CDy, CDz,
                        HartreeFock::ERIKernel::Coulomb, 0.0);
                    if (kernel == HartreeFock::ERIKernel::Coulomb)
                        return full;

                    const double long_range = _os_eri_primitive(
                        ppAB, ppCD, ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz,
                        ABx, ABy, ABz, CDx, CDy, CDz,
                        HartreeFock::ERIKernel::LongRange, omega);
                    return kernel == HartreeFock::ERIKernel::LongRange
                               ? long_range
                               : (full - long_range);
                }();
                eri += ppAB.coeff_product * (2.0 * ppCD.alpha) * ppCD.coeff_product * primitive_value;
            }
        return eri;
    };

    auto wceri_D = [&](int ax, int ay, int az, int bx, int by, int bz,
                       int cx, int cy, int cz, int dx, int dy, int dz) -> double
    {
        double eri = 0.0;
        for (const auto &ppAB : spAB.primitive_pairs)
            for (const auto &ppCD : spCD.primitive_pairs)
            {
                const auto primitive_value = [&]() -> double
                {
                    const double full = _os_eri_primitive(
                        ppAB, ppCD, ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz,
                        ABx, ABy, ABz, CDx, CDy, CDz,
                        HartreeFock::ERIKernel::Coulomb, 0.0);
                    if (kernel == HartreeFock::ERIKernel::Coulomb)
                        return full;

                    const double long_range = _os_eri_primitive(
                        ppAB, ppCD, ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz,
                        ABx, ABy, ABz, CDx, CDy, CDz,
                        HartreeFock::ERIKernel::LongRange, omega);
                    return kernel == HartreeFock::ERIKernel::LongRange
                               ? long_range
                               : (full - long_range);
                }();
                eri += ppAB.coeff_product * ppCD.coeff_product * (2.0 * ppCD.beta) * primitive_value;
            }
        return eri;
    };

    auto nceri = [&](int ax, int ay, int az, int bx, int by, int bz,
                     int cx, int cy, int cz, int dx, int dy, int dz) -> double
    {
        return _contracted_eri(spAB, spCD,
                               ax, ay, az, bx, by, bz,
                               cx, cy, cz, dx, dy, dz,
                               kernel, omega);
    };

    for (int q = 0; q < 3; ++q)
    {
        // Centre A: +2α·ERI(lA+ê_q) − lAq·ERI(lA−ê_q)
        {
            const int lAq = spAB.A._cartesian[q];
            const int axp = lAx + (q == 0), ayp = lAy + (q == 1), azp = lAz + (q == 2);
            result[0 * 3 + q] += wceri_A(axp, ayp, azp, lBx, lBy, lBz,
                                         lCx, lCy, lCz, lDx, lDy, lDz);
            if (lAq > 0)
            {
                const int axm = lAx - (q == 0), aym = lAy - (q == 1), azm = lAz - (q == 2);
                result[0 * 3 + q] -= static_cast<double>(lAq) *
                                     nceri(axm, aym, azm, lBx, lBy, lBz, lCx, lCy, lCz, lDx, lDy, lDz);
            }
        }
        // Centre B: +2β·ERI(lB+ê_q) − lBq·ERI(lB−ê_q)
        {
            const int lBq = spAB.B._cartesian[q];
            const int bxp = lBx + (q == 0), byp = lBy + (q == 1), bzp = lBz + (q == 2);
            result[1 * 3 + q] += wceri_B(lAx, lAy, lAz, bxp, byp, bzp,
                                         lCx, lCy, lCz, lDx, lDy, lDz);
            if (lBq > 0)
            {
                const int bxm = lBx - (q == 0), bym = lBy - (q == 1), bzm = lBz - (q == 2);
                result[1 * 3 + q] -= static_cast<double>(lBq) *
                                     nceri(lAx, lAy, lAz, bxm, bym, bzm, lCx, lCy, lCz, lDx, lDy, lDz);
            }
        }
        // Centre C: +2γ·ERI(lC+ê_q) − lCq·ERI(lC−ê_q)
        {
            const int lCq = spCD.A._cartesian[q];
            const int cxp = lCx + (q == 0), cyp = lCy + (q == 1), czp = lCz + (q == 2);
            result[2 * 3 + q] += wceri_C(lAx, lAy, lAz, lBx, lBy, lBz,
                                         cxp, cyp, czp, lDx, lDy, lDz);
            if (lCq > 0)
            {
                const int cxm = lCx - (q == 0), cym = lCy - (q == 1), czm = lCz - (q == 2);
                result[2 * 3 + q] -= static_cast<double>(lCq) *
                                     nceri(lAx, lAy, lAz, lBx, lBy, lBz, cxm, cym, czm, lDx, lDy, lDz);
            }
        }
        // Centre D: +2δ·ERI(lD+ê_q) − lDq·ERI(lD−ê_q)
        {
            const int lDq = spCD.B._cartesian[q];
            const int dxp = lDx + (q == 0), dyp = lDy + (q == 1), dzp = lDz + (q == 2);
            result[3 * 3 + q] += wceri_D(lAx, lAy, lAz, lBx, lBy, lBz,
                                         lCx, lCy, lCz, dxp, dyp, dzp);
            if (lDq > 0)
            {
                const int dxm = lDx - (q == 0), dym = lDy - (q == 1), dzm = lDz - (q == 2);
                result[3 * 3 + q] -= static_cast<double>(lDq) *
                                     nceri(lAx, lAy, lAz, lBx, lBy, lBz, lCx, lCy, lCz, dxm, dym, dzm);
            }
        }
    }
    return result;
}

double HartreeFock::ObaraSaika::_contracted_eri_elem_weighted_test(
    const HartreeFock::ShellPair &spAB,
    const HartreeFock::ShellPair &spCD,
    int lAx, int lAy, int lAz,
    int lBx, int lBy, int lBz,
    int lCx, int lCy, int lCz,
    int lDx, int lDy, int lDz,
    int weight_center,
    const HartreeFock::ERIKernel kernel,
    double omega)
{
    const double ABx = spAB.R[0], ABy = spAB.R[1], ABz = spAB.R[2];
    const double CDx = spCD.R[0], CDy = spCD.R[1], CDz = spCD.R[2];

    auto primitive_value = [&](const HartreeFock::PrimitivePair &ppAB,
                               const HartreeFock::PrimitivePair &ppCD) -> double
    {
        const double full = _os_eri_primitive(
            ppAB, ppCD, lAx, lAy, lAz, lBx, lBy, lBz, lCx, lCy, lCz, lDx, lDy, lDz,
            ABx, ABy, ABz, CDx, CDy, CDz,
            HartreeFock::ERIKernel::Coulomb, 0.0);
        if (kernel == HartreeFock::ERIKernel::Coulomb)
            return full;

        const double long_range = _os_eri_primitive(
            ppAB, ppCD, lAx, lAy, lAz, lBx, lBy, lBz, lCx, lCy, lCz, lDx, lDy, lDz,
            ABx, ABy, ABz, CDx, CDy, CDz,
            HartreeFock::ERIKernel::LongRange, omega);
        return kernel == HartreeFock::ERIKernel::LongRange ? long_range : (full - long_range);
    };

    double eri = 0.0;
    for (const auto &ppAB : spAB.primitive_pairs)
        for (const auto &ppCD : spCD.primitive_pairs)
        {
            const double value = primitive_value(ppAB, ppCD);
            switch (weight_center)
            {
                case 0:
                    eri += (2.0 * ppAB.alpha) * ppAB.coeff_product * ppCD.coeff_product * value;
                    break;
                case 1:
                    eri += ppAB.coeff_product * (2.0 * ppAB.beta) * ppCD.coeff_product * value;
                    break;
                case 2:
                    eri += ppAB.coeff_product * (2.0 * ppCD.alpha) * ppCD.coeff_product * value;
                    break;
                case 3:
                    eri += ppAB.coeff_product * ppCD.coeff_product * (2.0 * ppCD.beta) * value;
                    break;
                default:
                    throw std::runtime_error("invalid weighted centre for OS ERI derivative test hook");
            }
        }

    return eri;
}

// Forward declaration — defined later in this file before _compute_2e.
static Eigen::MatrixXd _compute_schwarz_table(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    std::size_t nbasis,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops);

namespace
{
    // Forward declaration — shared phase-1 ERI tensor build (defined before
    // _compute_2e). Used by the direct-SCF Fock builders below and _compute_2e.
    static void build_eri_tensor_shellwise(
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::size_t nb,
        const Eigen::MatrixXd &Q,
        HartreeFock::ERIKernel kernel,
        double omega,
        double tol_eri,
        const SymOps *sym_ops,
        std::vector<double> &eri);
} // namespace

// ─── Public: build 2e Fock (G = J - 0.5*K) ──────────────────────────────────
//
// Phase 1: build the full (μν|λσ) ERI tensor by iterating over unique shell-pair
//          quartets (p ≤ q) and filling all 8 permutation-symmetry slots.
// Phase 2: contract with density to form G[μν] = Σ_{λσ} P[λσ]·[(μν|λσ) − ½(μλ|νσ)].
//
// This avoids all symmetry-factor edge-cases in the scatter approach.
Eigen::MatrixXd HartreeFock::ObaraSaika::_compute_2e_fock(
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

    const Eigen::MatrixXd Q = _compute_schwarz_table(shell_pairs, nb, sym_ops);

    // ── Phase 1: build ERI tensor (shell-quartet iteration, H-10 step 2c) ─────
    // Identical tensor to the per-AO build; shared with _compute_2e and the UHF
    // direct-Fock builder.
    std::vector<double> eri(nb * nb * nb * nb, 0.0);
    build_eri_tensor_shellwise(shell_pairs, nb, Q, kernel, omega, tol_eri,
                               sym_ops, eri);

    // ── Phase 2: contract with density ────────────────────────────────────────
    // G[μ][ν] = Σ_{λσ} P[λσ] · ( ERI[μ][ν][λ][σ]  −  0.5 · ERI[μ][λ][ν][σ] )
    // Parallel over μ: thread i owns row i of G → no shared writes.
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

// ─── Public: UHF 2e Fock (G_alpha and G_beta) ────────────────────────────────
//
// UHF Fock formula (per spin σ ∈ {α, β}):
//   G_σ(μν) = Σ_{λσ} P_total(λσ)·(μν|λσ) − P_σ(λσ)·(μλ|νσ)
//
// Phase 1 is identical to _compute_2e_fock — the ERI tensor is spin-independent.
// Phase 2 contracts once for each spin simultaneously, avoiding a second O(N⁴) build.
std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
HartreeFock::ObaraSaika::_compute_2e_fock_uhf(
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

    const Eigen::MatrixXd Q = _compute_schwarz_table(shell_pairs, nb, sym_ops);

    // ── Phase 1: build ERI tensor (shell-quartet iteration, H-10 step 2c) ─────
    // The ERI tensor is spin-independent and identical to _compute_2e_fock's.
    std::vector<double> eri(nb * nb * nb * nb, 0.0);
    build_eri_tensor_shellwise(shell_pairs, nb, Q, kernel, omega, tol_eri,
                               sym_ops, eri);

    // ── Phase 2: spin-resolved contraction ───────────────────────────────────
    // Ga(μ,ν) += Pt(λ,σ)·(μν|λσ) − Pa(λ,σ)·(μλ|νσ)
    // Gb(μ,ν) += Pt(λ,σ)·(μν|λσ) − Pb(λ,σ)·(μλ|νσ)
    // Parallel over μ: each thread owns a full row of Ga and Gb → no races.
    const Eigen::MatrixXd Pt = Pa + Pb;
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
// See os.h. These fuse the quartet loop with the density contraction, so the
// only allocation is the nb^2 Fock matrix. Serial at this step; threading is a
// separate change because the accumulations are read-modify-write.

Eigen::MatrixXd HartreeFock::ObaraSaika::_compute_2e_fock_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops,
    HartreeFock::Integrals::FusedTerm term,
    bool density_screen)
{
    const std::size_t nb = nbasis;
    const Eigen::MatrixXd Q = _compute_schwarz_table(shell_pairs, nb, sym_ops);

    Eigen::MatrixXd G, Ga_unused, Gb_unused;
    HartreeFock::Integrals::FusedFockDensities dens;
    dens.P = &density;

    HartreeFock::Integrals::fused_fock_build(
        shell_pairs, nb, Q, kernel, omega, tol_eri,
        /*spin_resolved=*/false, dens, G, Ga_unused, Gb_unused,
        [](const HartreeFock::ShellPair &spAB, const HartreeFock::ShellPair &spCD,
           int lAx, int lAy, int lAz, int lBx, int lBy, int lBz,
           int lCx, int lCy, int lCz, int lDx, int lDy, int lDz,
           HartreeFock::ERIKernel k, double w)
        {
            return _contracted_eri(spAB, spCD, lAx, lAy, lAz, lBx, lBy, lBz,
                                   lCx, lCy, lCz, lDx, lDy, lDz, k, w);
        },
        sym_ops, term, {}, true, density_screen);
    return G;
}

std::vector<Eigen::MatrixXd> HartreeFock::ObaraSaika::_compute_2e_fock_batch_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    std::span<const HartreeFock::Integrals::FockChannel> channels,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops,
    bool density_screen)
{
    const Eigen::MatrixXd Q = _compute_schwarz_table(shell_pairs, nbasis, sym_ops);
    Eigen::MatrixXd unused;
    std::vector<Eigen::MatrixXd> out;
    HartreeFock::Integrals::FusedFockDensities dens;
    dens.channels = channels;
    HartreeFock::Integrals::fused_fock_build(
        shell_pairs, nbasis, Q, kernel, omega, tol_eri,
        /*spin_resolved=*/false, dens, unused, unused, unused,
        [](const HartreeFock::ShellPair &spAB, const HartreeFock::ShellPair &spCD,
           int lAx, int lAy, int lAz, int lBx, int lBy, int lBz,
           int lCx, int lCy, int lCz, int lDx, int lDy, int lDz,
           HartreeFock::ERIKernel k, double w)
        {
            return _contracted_eri(spAB, spCD, lAx, lAy, lAz, lBx, lBy, lBz,
                                   lCx, lCy, lCz, lDx, lDy, lDz, k, w);
        },
        sym_ops, HartreeFock::Integrals::FusedTerm::Combined, {}, true, density_screen, &out);
    return out;
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
HartreeFock::ObaraSaika::_compute_2e_jk_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &density,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    const Eigen::MatrixXd Q = _compute_schwarz_table(shell_pairs, nbasis, sym_ops);
    Eigen::MatrixXd J, K, unused;
    HartreeFock::Integrals::FusedFockDensities dens;
    dens.P = &density;
    HartreeFock::Integrals::fused_fock_build(
        shell_pairs, nbasis, Q, kernel, omega, tol_eri,
        /*spin_resolved=*/false, dens, J, K, unused,
        [](const HartreeFock::ShellPair &spAB, const HartreeFock::ShellPair &spCD,
           int lAx, int lAy, int lAz, int lBx, int lBy, int lBz,
           int lCx, int lCy, int lCz, int lDx, int lDy, int lDz,
           HartreeFock::ERIKernel k, double w)
        {
            return _contracted_eri(spAB, spCD, lAx, lAy, lAz, lBx, lBy, lBz,
                                   lCx, lCy, lCz, lDx, lDy, lDz, k, w);
        },
        sym_ops, HartreeFock::Integrals::FusedTerm::RawCoulombExchange);
    return {std::move(J), std::move(K)};
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
HartreeFock::ObaraSaika::_compute_2e_fock_uhf_direct(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &Pa,
    const Eigen::MatrixXd &Pb,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops,
    HartreeFock::Integrals::FusedTerm term,
    bool density_screen)
{
    const std::size_t nb = nbasis;
    const Eigen::MatrixXd Q = _compute_schwarz_table(shell_pairs, nb, sym_ops);

    const Eigen::MatrixXd Pt = Pa + Pb;
    Eigen::MatrixXd G_unused, Ga, Gb;
    HartreeFock::Integrals::FusedFockDensities dens;
    dens.Pt = &Pt;
    dens.Pa = &Pa;
    dens.Pb = &Pb;

    HartreeFock::Integrals::fused_fock_build(
        shell_pairs, nb, Q, kernel, omega, tol_eri,
        /*spin_resolved=*/true, dens, G_unused, Ga, Gb,
        [](const HartreeFock::ShellPair &spAB, const HartreeFock::ShellPair &spCD,
           int lAx, int lAy, int lAz, int lBx, int lBy, int lBz,
           int lCx, int lCy, int lCz, int lDx, int lDy, int lDz,
           HartreeFock::ERIKernel k, double w)
        {
            return _contracted_eri(spAB, spCD, lAx, lAy, lAz, lBx, lBy, lBz,
                                   lCx, lCy, lCz, lDx, lDy, lDz, k, w);
        },
        sym_ops, term, {}, true, density_screen);
    return {Ga, Gb};
}

// ─── Cross-overlap between two basis sets ────────────────────────────────────
//
// Computes S_cross(μ, ν) = <χ_μ^large | χ_ν^small> using the same Obara-Saika
// 1D recursion as the standard overlap.  The two bases are defined on the same
// molecule but may differ in size (e.g. large = 6-31G, small = STO-3G).
//
// Used for basis-set projection: projecting small-basis MOs onto a larger basis.
Eigen::MatrixXd HartreeFock::ObaraSaika::_compute_cross_overlap(
    const HartreeFock::Basis &large_basis,
    const HartreeFock::Basis &small_basis)
{
    const std::size_t nb_large = large_basis.nbasis();
    const std::size_t nb_small = small_basis.nbasis();
    Eigen::MatrixXd S_cross = Eigen::MatrixXd::Zero(nb_large, nb_small);

    const auto &large_bfs = large_basis._basis_functions;
    const auto &small_bfs = small_basis._basis_functions;

    for (std::size_t mu = 0; mu < nb_large; ++mu)
    {
        const HartreeFock::ContractedView &cvA = large_bfs[mu];
        const HartreeFock::Shell &shellA = *cvA._shell;
        const int lAx = cvA._cartesian[0];
        const int lAy = cvA._cartesian[1];
        const int lAz = cvA._cartesian[2];
        const Eigen::Vector3d &A = shellA._center;

        for (std::size_t nu = 0; nu < nb_small; ++nu)
        {
            const HartreeFock::ContractedView &cvB = small_bfs[nu];
            const HartreeFock::Shell &shellB = *cvB._shell;
            const int lBx = cvB._cartesian[0];
            const int lBy = cvB._cartesian[1];
            const int lBz = cvB._cartesian[2];
            const Eigen::Vector3d &B = shellB._center;

            const double R2 = (A - B).squaredNorm();

            double s = 0.0;
            for (int i = 0; i < static_cast<int>(shellA.nprimitives()); ++i)
            {
                const double alpha = shellA._primitives[i];
                const double cA = shellA._coefficients[i] * shellA._normalizations[i];

                for (int j = 0; j < static_cast<int>(shellB.nprimitives()); ++j)
                {
                    const double beta = shellB._primitives[j];
                    const double cB = shellB._coefficients[j] * shellB._normalizations[j];
                    const double zeta = alpha + beta;
                    const double inv_zeta = 1.0 / zeta;
                    const double half_inv_zeta = inv_zeta * 0.5;

                    const Eigen::Vector3d P = (alpha * A + beta * B) * inv_zeta;
                    const Eigen::Vector3d pA = P - A;
                    const Eigen::Vector3d pB = P - B;

                    const double prefactor = std::pow(std::numbers::pi * inv_zeta, 1.5) * std::exp(-alpha * beta * inv_zeta * R2);

                    const double Sx = _os_1d(half_inv_zeta, pA[0], pB[0], lAx, lBx);
                    const double Sy = _os_1d(half_inv_zeta, pA[1], pB[1], lAy, lBy);
                    const double Sz = _os_1d(half_inv_zeta, pA[2], pB[2], lAz, lBz);

                    s += cA * cB * prefactor * Sx * Sy * Sz;
                }
            }
            S_cross(mu, nu) = s;
        }
    }

    return S_cross;
}

// ─── Schwarz screening table ─────────────────────────────────────────────────
//
// Q(i,j) = sqrt(|(ij|ij)|) for each basis-function pair covered by a shell pair.
// Bounds any quartet: |(ij|kl)| ≤ Q(i,j)·Q(k,l)  (Cauchy-Schwarz inequality).
static Eigen::MatrixXd _compute_schwarz_table(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    std::size_t nbasis,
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
            // Q(i,j) = sqrt((ij|ij)) is a two-electron diagonal bound, so any
            // AO phase picked up by the pair cancels between the bra and ket.
            // A pair orbit that looks "odd" for one-electron matrices is still
            // valid here and must not be screened away.
            (void)forced_zero;
            if (orbit.front().i != i || orbit.front().j != j)
                continue;
        }

        const int lAx = sp.A._cartesian[0], lAy = sp.A._cartesian[1], lAz = sp.A._cartesian[2];
        const int lBx = sp.B._cartesian[0], lBy = sp.B._cartesian[1], lBz = sp.B._cartesian[2];

        const double diag = _contracted_eri(sp, sp,
                                            lAx, lAy, lAz, lBx, lBy, lBz,
                                            lAx, lAy, lAz, lBx, lBy, lBz,
                                            HartreeFock::ERIKernel::Coulomb, 0.0);
        const double q = std::sqrt(std::abs(diag));
        if (!use_sym)
        {
            Q(i, j) = q;
            Q(j, i) = q;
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

namespace
{
    // ─── Shared phase-1 ERI tensor build (H-10 step 2b/2c) ───────────────────
    //
    // Fill the dense (μν|λσ) tensor `eri` (size nb^4, must be pre-zeroed) by
    // iterating shell-quartet by shell-quartet instead of per Cartesian-AO. The
    // shell grouping is reconstructed from the per-AO shell_pairs list (every AO
    // is reachable via build_shellpairs' diagonal pairs). The per-component
    // Schwarz screening, symmetry orbit, contracted-ERI evaluation, and 8-fold
    // store-only scatter are unchanged — they run in the inner component loops.
    // The contracted value comes from the same _contracted_eri on the same per-
    // component ShellPair, and the scatter is store-only, so the result is
    // bitwise-identical to the per-AO build regardless of visitation order.
    //
    // Shared by _compute_2e (conventional SCF) and the direct-SCF Fock builders
    // _compute_2e_fock / _compute_2e_fock_uhf, whose phase-1 builds were byte-
    // identical.
    static void build_eri_tensor_shellwise(
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::size_t nb,
        const Eigen::MatrixXd &Q,
        HartreeFock::ERIKernel kernel,
        double omega,
        double tol_eri,
        const SymOps *sym_ops,
        std::vector<double> &eri)
    {
        const std::size_t nb2 = nb * nb;
        const std::size_t nb3 = nb * nb * nb;
        const bool use_sym = use_symmetry_ops(sym_ops);

        std::vector<const HartreeFock::ContractedView *> ao_views;
        const std::vector<OsShellGroup> groups =
            shell_groups_from_pairs(shell_pairs, nb, ao_views);
        const std::size_t ngroups = groups.size();

        // Bra shell pairs (sa <= sb) enumerated into a flat list, distributed
        // with schedule(dynamic) for load balance. The bra-ket and AO upper-
        // triangle canonical restrictions are applied per component inside,
        // reproducing the old per-AO upper triangle + canonicalization exactly.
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

        // Precompute O(1) (i, j) -> ShellPair* lookup and per-group-pair qmax
        // for block-level Schwarz screening (mirrors fused_fock.h).
        std::vector<const HartreeFock::ShellPair *> pair_of(nb * nb, nullptr);
        for (const auto &sp : shell_pairs)
        {
            const std::size_t ia = sp.A._index;
            const std::size_t ib = sp.B._index;
            pair_of[ia * nb + ib] = &sp;
            pair_of[ib * nb + ia] = &sp;
        }
        std::vector<double> qmax(ngp, 0.0);
        for (std::size_t gp = 0; gp < ngp; ++gp)
        {
            const OsShellGroup &gA = groups[group_pairs[gp].a];
            const OsShellGroup &gB = groups[group_pairs[gp].b];
            double m = 0.0;
            for (std::size_t ca = 0; ca < gA.n_components; ++ca)
            {
                const std::size_t i = ao_views[gA.first_ao + ca]->_index;
                for (std::size_t cb = 0; cb < gB.n_components; ++cb)
                {
                    const std::size_t j = ao_views[gB.first_ao + cb]->_index;
                    m = std::max(m, Q(i, j));
                }
            }
            qmax[gp] = m;
        }

        // MPI: partition the bra shell-pair triangle across ranks; OpenMP splits
        // each rank's stripe within the node — the hybrid. A canonical quartet
        // (i,j,k,l) is produced by exactly one bra, so each rank fills a disjoint
        // set of tensor entries and the rest stay zero; the MPI_Allreduce(SUM)
        // below then merges them exactly. Serial builds have rank 0 / size 1, so
        // the stride degrades to the full loop and the reduce is a no-op —
        // byte-identical to the pre-MPI path.
        const int mpi_rank = HartreeFock::Mpi::rank();
        const int mpi_size = HartreeFock::Mpi::size();

#pragma omp parallel for schedule(dynamic, 8)
        for (std::size_t bra = 0; bra < ngp; ++bra)
        {
            if (mpi_size > 1 &&
                static_cast<int>(bra % static_cast<std::size_t>(mpi_size)) != mpi_rank)
                continue;

            const OsShellGroup &gA = groups[group_pairs[bra].a];
            const OsShellGroup &gB = groups[group_pairs[bra].b];

            // Iterate every ket shell pair; the per-component bra-ket canonical
            // check below ((k,l) >=_lex (i,j)) is the exact filter, so we must
            // not prune ket shell pairs by their flat index — the lex ordering
            // of component AO indices is not monotonic in the shell-pair index.
            for (std::size_t ket = 0; ket < ngp; ++ket)
            {
                if (qmax[bra] * qmax[ket] < tol_eri)
                    continue;
                const OsShellGroup &gC = groups[group_pairs[ket].a];
                const OsShellGroup &gD = groups[group_pairs[ket].b];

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

                        const HartreeFock::ShellPair &spAB = *pair_of[i * nb + j];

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

                                // Schwarz screening: |(ij|kl)| ≤ Q(i,j)·Q(k,l)
                                if (Q(i, j) * Q(k, l) < tol_eri)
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

                                const HartreeFock::ShellPair &spCD = *pair_of[k * nb + l];
                                const double val = _contracted_eri(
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
                                    write_eri_permutations(eri, nb, nb2, nb3,
                                                           elem.i, elem.j, elem.k, elem.l,
                                                           static_cast<double>(elem.sign) * val);
                            }
                        }
                    }
                }
            }
        }

        // Merge the per-rank partial tensors into the full, replicated tensor on
        // every rank. No-op when serial (size 1). Each canonical entry was
        // written by a single rank, so a plain sum reconstructs the whole tensor.
        HartreeFock::Mpi::allreduce_inplace(eri.data(), eri.size());
    }

} // namespace

// Compute ERI and store it for conventional SCF
std::vector<double> HartreeFock::ObaraSaika::_compute_2e(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const HartreeFock::ERIKernel kernel,
    const double omega,
    const double tol_eri,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops)
{
    const std::size_t nb = nbasis;

    const Eigen::MatrixXd Q = _compute_schwarz_table(shell_pairs, nb, sym_ops);

    // ── Phase 1: build ERI tensor (shell-quartet iteration, H-10 step 2b) ─────
    std::vector<double> eri(nb * nb * nb * nb, 0.0);
    build_eri_tensor_shellwise(shell_pairs, nb, Q, kernel, omega, tol_eri,
                               sym_ops, eri);

    return eri;
}

Eigen::MatrixXd HartreeFock::ObaraSaika::_compute_fock_rhf(const std::vector<double> &_eri, const Eigen::MatrixXd &density, const std::size_t nbasis)
{
    const std::size_t nb = nbasis;
    const std::size_t nb2 = nb * nb;
    const std::size_t nb3 = nb * nb * nb;
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(nb, nb);

    // Transpose density once so D_T(sig, lam) = density(lam, sig) streams at
    // unit stride in the innermost sig loop, and accumulate into a register
    // scalar to eliminate O(nb^4) stores and inner-loop false sharing.
    const Eigen::MatrixXd D_T = density.transpose();
    const double *d_data = D_T.data();
    const double *eri_data = _eri.data();

#pragma omp parallel for schedule(dynamic, 4)
    for (std::size_t mu = 0; mu < nb; ++mu)
    {
        const double *eri_mu = eri_data + mu * nb3;
        for (std::size_t nu = 0; nu < nb; ++nu)
        {
            const double *c_base = eri_mu + nu * nb2;
            const double *e_base = eri_mu + nu * nb;
            double acc = 0.0;
            for (std::size_t lam = 0; lam < nb; ++lam)
            {
                const double *d_lam = d_data + lam * nb;
                const double *c_lam = c_base + lam * nb;
                const double *e_lam = e_base + lam * nb2;
#pragma omp simd reduction(+:acc)
                for (std::size_t sig = 0; sig < nb; ++sig)
                    acc += d_lam[sig] * (c_lam[sig] - 0.5 * e_lam[sig]);
            }
            G(mu, nu) = acc;
        }
    }

    return G;
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd> HartreeFock::ObaraSaika::_compute_fock_uhf(
    const std::vector<double> &_eri,
    const Eigen::MatrixXd &Pa,
    const Eigen::MatrixXd &Pb,
    std::size_t nbasis)
{
    const std::size_t nb = nbasis;
    const std::size_t nb2 = nb * nb;
    const std::size_t nb3 = nb * nb * nb;

    const Eigen::MatrixXd Pt_T = (Pa + Pb).transpose();
    const Eigen::MatrixXd Pa_T = Pa.transpose();
    const Eigen::MatrixXd Pb_T = Pb.transpose();
    const double *pt_data = Pt_T.data();
    const double *pa_data = Pa_T.data();
    const double *pb_data = Pb_T.data();
    const double *eri_data = _eri.data();

    Eigen::MatrixXd Ga = Eigen::MatrixXd::Zero(nb, nb);
    Eigen::MatrixXd Gb = Eigen::MatrixXd::Zero(nb, nb);

#pragma omp parallel for schedule(dynamic, 4)
    for (std::size_t mu = 0; mu < nb; ++mu)
    {
        const double *eri_mu = eri_data + mu * nb3;
        for (std::size_t nu = 0; nu < nb; ++nu)
        {
            const double *c_base = eri_mu + nu * nb2;
            const double *e_base = eri_mu + nu * nb;
            double acc_a = 0.0;
            double acc_b = 0.0;
            for (std::size_t lam = 0; lam < nb; ++lam)
            {
                const double *pt_lam = pt_data + lam * nb;
                const double *pa_lam = pa_data + lam * nb;
                const double *pb_lam = pb_data + lam * nb;
                const double *c_lam = c_base + lam * nb;
                const double *e_lam = e_base + lam * nb2;
#pragma omp simd reduction(+:acc_a, acc_b)
                for (std::size_t sig = 0; sig < nb; ++sig)
                {
                    const double coulomb = c_lam[sig];
                    const double exch = e_lam[sig];
                    const double j_val = pt_lam[sig] * coulomb;
                    acc_a += j_val - pa_lam[sig] * exch;
                    acc_b += j_val - pb_lam[sig] * exch;
                }
            }
            Ga(mu, nu) = acc_a;
            Gb(mu, nu) = acc_b;
        }
    }

    return {Ga, Gb};
}

void HartreeFock::ObaraSaika::release_thread_scratch() noexcept
{
    _eri_scratch = EriScratch{};
}
