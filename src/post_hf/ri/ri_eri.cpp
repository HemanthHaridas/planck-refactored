#include "ri_eri.h"

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <vector>

#include "base/mpi_env.h"      // RI under MPI: docs/RI_MPI_SCOPE.md (M1)
#include "base/tables.h"
#include "basis/basis.h"        // BasisFunctions::_cartesian_shell_order
#include "basis/spherical.h"    // BasisFunctions::cart_to_sph_block (spherical aux)
#include "lookup/elements.h"
#include "lookup/boys.h"        // HartreeFock::Lookup::boys
#include "integrals/shellpair.h"
#include "ri_block.h"           // shell-block 3c/2c kernels (docs/RI_KERNEL_PERFORMANCE.md)
#include "integrals/hgp_deriv2_block_eri.h" // second derivatives (docs/RI_JK_HESSIAN.md)

namespace
{
    // RI under MPI (docs/RI_MPI_SCOPE.md, M1): every RI contraction is a sum
    // over aux functions (or AO pairs), so each rank sums the indices it owns
    // (HartreeFock::Mpi::Stripe) and one allreduce completes it. The data stay
    // replicated. Serial builds own every index and the reduce is a no-op,
    // so the serial path is unchanged. Every rank must reach every reduce:
    // never call these from a rank-dependent branch or an OpenMP region.
    void sum_over_ranks(Eigen::MatrixXd &M)
    {
        HartreeFock::Mpi::allreduce_inplace(M.data(), static_cast<std::size_t>(M.size()));
    }
    void sum_over_ranks(Eigen::RowVectorXd &v)
    {
        HartreeFock::Mpi::allreduce_inplace(v.data(), static_cast<std::size_t>(v.size()));
    }

    struct ThreeCenterScratch
    {
        int ax_dim = 0;
        int ay_dim = 0;
        int az_dim = 0;
        int cx_dim = 0;
        int cy_dim = 0;
        int cz_dim = 0;
        int m_dim = 0;
        std::size_t ax_stride = 0;
        std::size_t ay_stride = 0;
        std::size_t az_stride = 0;
        std::size_t cx_stride = 0;
        std::size_t cy_stride = 0;
        std::size_t cz_stride = 0;
        // One grow-only buffer per thread, reused across primitive calls: the
        // per-call heap vector was ~20 % of the RI derivative loop (G6).
        // assign() still zero-fills, so the values are unchanged. Not
        // reentrant, and nothing calls it recursively.
        std::vector<double> &data = buffer();
        static std::vector<double> &buffer()
        {
            thread_local std::vector<double> b;
            return b;
        }

        ThreeCenterScratch(
            int lABx, int lABy, int lABz,
            int lCx, int lCy, int lCz,
            int mmax)
        {
            ax_dim = lABx + 1;
            ay_dim = lABy + 1;
            az_dim = lABz + 1;
            cx_dim = lCx + 1;
            cy_dim = lCy + 1;
            cz_dim = lCz + 1;
            m_dim = mmax + 1;

            cz_stride = 1;
            cy_stride = static_cast<std::size_t>(cz_dim) * cz_stride;
            cx_stride = static_cast<std::size_t>(cy_dim) * cy_stride;
            az_stride = static_cast<std::size_t>(cx_dim) * cx_stride;
            ay_stride = static_cast<std::size_t>(az_dim) * az_stride;
            ax_stride = static_cast<std::size_t>(ay_dim) * ay_stride;

            const std::size_t spatial =
                static_cast<std::size_t>(ax_dim) * ay_dim * az_dim *
                cx_dim * cy_dim * cz_dim;
            data.assign(spatial * static_cast<std::size_t>(m_dim), 0.0);
        }

        std::size_t spatial_index(
            int ax, int ay, int az,
            int cx, int cy, int cz) const
        {
            return static_cast<std::size_t>(ax) * ax_stride +
                   static_cast<std::size_t>(ay) * ay_stride +
                   static_cast<std::size_t>(az) * az_stride +
                   static_cast<std::size_t>(cx) * cx_stride +
                   static_cast<std::size_t>(cy) * cy_stride +
                   static_cast<std::size_t>(cz) * cz_stride;
        }

        double &v(
            int ax, int ay, int az,
            int cx, int cy, int cz,
            int m)
        {
            return data[spatial_index(ax, ay, az, cx, cy, cz) *
                            static_cast<std::size_t>(m_dim) +
                        static_cast<std::size_t>(m)];
        }
    };

    struct TwoCenterScratch
    {
        int ax_dim = 0;
        int ay_dim = 0;
        int az_dim = 0;
        int bx_dim = 0;
        int by_dim = 0;
        int bz_dim = 0;
        int m_dim = 0;
        std::size_t ax_stride = 0;
        std::size_t ay_stride = 0;
        std::size_t az_stride = 0;
        std::size_t bx_stride = 0;
        std::size_t by_stride = 0;
        std::size_t bz_stride = 0;
        std::vector<double> &data = buffer(); // as ThreeCenterScratch
        static std::vector<double> &buffer()
        {
            thread_local std::vector<double> b;
            return b;
        }

        TwoCenterScratch(
            int lAx, int lAy, int lAz,
            int lBx, int lBy, int lBz,
            int mmax)
        {
            ax_dim = lAx + 1;
            ay_dim = lAy + 1;
            az_dim = lAz + 1;
            bx_dim = lBx + 1;
            by_dim = lBy + 1;
            bz_dim = lBz + 1;
            m_dim = mmax + 1;

            bz_stride = 1;
            by_stride = static_cast<std::size_t>(bz_dim) * bz_stride;
            bx_stride = static_cast<std::size_t>(by_dim) * by_stride;
            az_stride = static_cast<std::size_t>(bx_dim) * bx_stride;
            ay_stride = static_cast<std::size_t>(az_dim) * az_stride;
            ax_stride = static_cast<std::size_t>(ay_dim) * ay_stride;

            const std::size_t spatial =
                static_cast<std::size_t>(ax_dim) * ay_dim * az_dim *
                bx_dim * by_dim * bz_dim;
            data.assign(spatial * static_cast<std::size_t>(m_dim), 0.0);
        }

        std::size_t spatial_index(
            int ax, int ay, int az,
            int bx, int by, int bz) const
        {
            return static_cast<std::size_t>(ax) * ax_stride +
                   static_cast<std::size_t>(ay) * ay_stride +
                   static_cast<std::size_t>(az) * az_stride +
                   static_cast<std::size_t>(bx) * bx_stride +
                   static_cast<std::size_t>(by) * by_stride +
                   static_cast<std::size_t>(bz) * bz_stride;
        }

        double &v(
            int ax, int ay, int az,
            int bx, int by, int bz,
            int m)
        {
            return data[spatial_index(ax, ay, az, bx, by, bz) *
                            static_cast<std::size_t>(m_dim) +
                        static_cast<std::size_t>(m)];
        }
    };

    double three_center_hrr_ab(
        const ThreeCenterScratch &scratch,
        const int lAx, const int lAy, const int lAz,
        const int lBx, const int lBy, const int lBz,
        const int lCx, const int lCy, const int lCz,
        const Eigen::Vector3d &AB)
    {
        const int lABx = lAx + lBx;
        const int lABy = lAy + lBy;
        const int lABz = lAz + lBz;

        if (lBx == 0 && lBy == 0 && lBz == 0)
            return scratch.data[scratch.spatial_index(lAx, lAy, lAz, lCx, lCy, lCz) *
                                    static_cast<std::size_t>(scratch.m_dim)];

        std::vector<double> work(
            static_cast<std::size_t>(lABx + 1) *
                static_cast<std::size_t>(lABy + 1) *
                static_cast<std::size_t>(lABz + 1),
            0.0);

        auto idx = [=](int ax, int ay, int az) {
            return (static_cast<std::size_t>(ax) * static_cast<std::size_t>(lABy + 1) +
                    static_cast<std::size_t>(ay)) *
                       static_cast<std::size_t>(lABz + 1) +
                   static_cast<std::size_t>(az);
        };

        for (int ax = 0; ax <= lABx; ++ax)
            for (int ay = 0; ay <= lABy; ++ay)
                for (int az = 0; az <= lABz; ++az)
                    work[idx(ax, ay, az)] = scratch.data[
                        scratch.spatial_index(ax, ay, az, lCx, lCy, lCz) *
                        static_cast<std::size_t>(scratch.m_dim)];

        for (int kz = 0; kz < lBz; ++kz)
            for (int ax = 0; ax <= lABx; ++ax)
                for (int ay = 0; ay <= lABy; ++ay)
                    for (int az = 0; az <= lABz - kz - 1; ++az)
                        work[idx(ax, ay, az)] =
                            work[idx(ax, ay, az + 1)] + AB.z() * work[idx(ax, ay, az)];

        for (int ky = 0; ky < lBy; ++ky)
            for (int ax = 0; ax <= lABx; ++ax)
                for (int ay = 0; ay <= lABy - ky - 1; ++ay)
                    for (int az = 0; az <= lAz; ++az)
                        work[idx(ax, ay, az)] =
                            work[idx(ax, ay + 1, az)] + AB.y() * work[idx(ax, ay, az)];

        for (int kx = 0; kx < lBx; ++kx)
            for (int ax = 0; ax <= lABx - kx - 1; ++ax)
                for (int ay = 0; ay <= lAy; ++ay)
                    for (int az = 0; az <= lAz; ++az)
                        work[idx(ax, ay, az)] =
                            work[idx(ax + 1, ay, az)] + AB.x() * work[idx(ax, ay, az)];

        return work[idx(lAx, lAy, lAz)];
    }

    // Single-primitive 2-center ERI (P|Q):
    //
    //     (P|Q) = ∫∫ G_P(r1) [1/r12] G_Q(r2) dr1 dr2
    //
    // For unnormalized primitive Gaussians G_P on center A with exponent α and
    // G_Q on center B with exponent β, with angular components (lAx,lAy,lAz)
    // and (lBx,lBy,lBz) respectively:
    //
    //   T  = αβ/(α+β) · |A−B|²
    //   K  = 2π^(5/2) / (αβ √(α+β))
    //   seed: (s|s)^(m) = K · F_m(T)
    //
    // Then the OS-style VRR on the A-side reads (for axis q ∈ {x,y,z}):
    //
    //   (a+1_q, 0)^(m) = (A−A)_q · (a,0)^(m)
    //                  + (W−A)_q · (a,0)^(m+1)
    //                  + (a_q/(2α)) · [(a−1_q, 0)^(m) − (β/(α+β))(a−1_q, 0)^(m+1)]
    //
    // where W = (α·A + β·B)/(α+β). The first term vanishes because the
    // Gaussian center is A itself: (A−A)_q = 0. So this reduces to the same
    // recurrence shape as the nuclear-attraction VRR with PA→0 and PC→QA = A−W.
    //
    // After the A-side VRR is built, the B-side must retain the full ladder of
    // lower-A intermediates. The second-center recurrence contains the same
    // same-center lowering term as A plus a cross term proportional to the
    // angular momentum already present on A.
    //
    // Reference: Obara & Saika, J. Chem. Phys. 84 (1986) 3963 — eq. (19) of
    // the 2c reduction discussed in §III.C.
    double _2c_eri_primitive(
        const Eigen::Vector3d &A, double alpha,
        const Eigen::Vector3d &B, double beta,
        int lAx, int lAy, int lAz,
        int lBx, int lBy, int lBz,
        double omega = 0.0)
    {
        const double zeta = alpha + beta;
        const double rho = alpha * beta / zeta;
        const Eigen::Vector3d AB = A - B;
        // erf(ω r)/r (ω > 0): every ρ in the recurrence becomes λρ and the
        // seed gains √λ, λ = ω²/(ω² + ρ) (screened_kernel_data in os.cpp).
        const double lam = omega > 0.0 ? omega * omega / (omega * omega + rho) : 1.0;
        const double T = lam * rho * AB.squaredNorm();

        // Seed prefactor K = 2π^(5/2) / (αβ √(α+β)). This is the
        // (s|s) ERI scaling for two Gaussians of unit contraction coefficient.
        // π^(5/2) = π² · √π — pre-computed once at function entry rather than
        // constexpr, since std::sqrt is not constexpr until C++26.
        static const double TWO_PI_TO_5_2 =
            2.0 * std::numbers::pi * std::numbers::pi *
            std::sqrt(std::numbers::pi);
        const double K = std::sqrt(lam) * TWO_PI_TO_5_2 / (alpha * beta * std::sqrt(zeta));

        const int LA = lAx + lAy + lAz;
        const int LB = lBx + lBy + lBz;
        const int LT = LA + LB;

        // Phase 1: A-side VRR. Build V[ax][ay][az][m] over m ∈ [0, LT - axyz].
        // Indexing layout: m is the contiguous (innermost) axis, matching the
        // OS 4-center engine's scratch convention.
        // W = (αA + βB)/(α+β); we only need (W−A) which equals (β/(α+β))(B−A).
        // Materialize the displacement before scaling so editor linters don't
        // trip over Eigen's expression-template operator* here.
        Eigen::Vector3d WmA = B - A;
        WmA *= lam * (beta / zeta);
        const double inv_2alpha = 0.5 / alpha;
        const double rho_over_alpha = lam * rho / alpha; // (β/(α+β)) = ρ/α

        TwoCenterScratch scratch(lAx, lAy, lAz, lBx, lBy, lBz, LT);
        double F[4 * MAX_L + 1]; // one vector Boys call, bitwise = per-order loop
        HartreeFock::Lookup::boys_vec(T, std::span<double>(F, LT + 1));
        for (int m = 0; m <= LT; ++m)
            scratch.v(0, 0, 0, 0, 0, 0, m) = K * F[m];

        // ── A-VRR x ───────────────────────────────────────────────────────
        // Term (PA)·(a-1,m) vanishes because PA = (A−A) = 0 in 2-center.
        for (int ax = 1; ax <= lAx; ++ax)
        {
            const int mlim = LT - ax;
            for (int m = 0; m <= mlim; ++m)
            {
                scratch.v(ax, 0, 0, 0, 0, 0, m) =
                    WmA.x() * scratch.v(ax - 1, 0, 0, 0, 0, 0, m + 1);
                if (ax > 1)
                    scratch.v(ax, 0, 0, 0, 0, 0, m) +=
                        (ax - 1) * inv_2alpha *
                        (scratch.v(ax - 2, 0, 0, 0, 0, 0, m) -
                         rho_over_alpha * scratch.v(ax - 2, 0, 0, 0, 0, 0, m + 1));
            }
        }

        // ── A-VRR y ───────────────────────────────────────────────────────
        for (int ax = 0; ax <= lAx; ++ax)
            for (int ay = 1; ay <= lAy; ++ay)
            {
                const int mlim = LT - ax - ay;
                if (mlim < 0) continue;
                for (int m = 0; m <= mlim; ++m)
                {
                    scratch.v(ax, ay, 0, 0, 0, 0, m) =
                        WmA.y() * scratch.v(ax, ay - 1, 0, 0, 0, 0, m + 1);
                    if (ay > 1)
                        scratch.v(ax, ay, 0, 0, 0, 0, m) +=
                            (ay - 1) * inv_2alpha *
                            (scratch.v(ax, ay - 2, 0, 0, 0, 0, m) -
                             rho_over_alpha * scratch.v(ax, ay - 2, 0, 0, 0, 0, m + 1));
                }
            }

        // ── A-VRR z ───────────────────────────────────────────────────────
        for (int ax = 0; ax <= lAx; ++ax)
            for (int ay = 0; ay <= lAy; ++ay)
                for (int az = 1; az <= lAz; ++az)
                {
                    const int mlim = LT - ax - ay - az;
                    if (mlim < 0) continue;
                    for (int m = 0; m <= mlim; ++m)
                    {
                        scratch.v(ax, ay, az, 0, 0, 0, m) =
                            WmA.z() * scratch.v(ax, ay, az - 1, 0, 0, 0, m + 1);
                        if (az > 1)
                            scratch.v(ax, ay, az, 0, 0, 0, m) +=
                                (az - 1) * inv_2alpha *
                                (scratch.v(ax, ay, az - 2, 0, 0, 0, m) -
                                 rho_over_alpha * scratch.v(ax, ay, az - 2, 0, 0, 0, m + 1));
                    }
                }

        if (LB == 0)
            return scratch.v(lAx, lAy, lAz, 0, 0, 0, 0);

        // Phase 2: B-side VRR. Unlike the A-only recurrence, this pass needs
        // the full ladder of lower-A intermediates because the OS recurrence
        // contains the cross term proportional to a_q when angular momentum is
        // transferred onto the second center.
        // Same linter-safe pattern as WmA: keep this as a concrete Vector3d
        // before applying the scalar factor.
        Eigen::Vector3d WmB = A - B;
        WmB *= lam * (alpha / zeta);
        const double inv_2beta = 0.5 / beta;
        const double rho_over_beta = lam * rho / beta;
        const double inv_2zeta = lam * 0.5 / zeta;

        // Build B-side angular momentum against every lower-A intermediate so
        // the OS cross term can couple already-raised A quanta into B.
        for (int ax = 0; ax <= lAx; ++ax)
            for (int ay = 0; ay <= lAy; ++ay)
                for (int az = 0; az <= lAz; ++az)
                    for (int bx = 1; bx <= lBx; ++bx)
                    {
                        const int mlim = LT - ax - ay - az - bx;
                        if (mlim < 0) continue;
                        for (int m = 0; m <= mlim; ++m)
                        {
                            scratch.v(ax, ay, az, bx, 0, 0, m) =
                                WmB.x() * scratch.v(ax, ay, az, bx - 1, 0, 0, m + 1);
                            if (bx > 1)
                                scratch.v(ax, ay, az, bx, 0, 0, m) +=
                                    (bx - 1) * inv_2beta *
                                    (scratch.v(ax, ay, az, bx - 2, 0, 0, m) -
                                     rho_over_beta * scratch.v(ax, ay, az, bx - 2, 0, 0, m + 1));
                            if (ax > 0)
                                scratch.v(ax, ay, az, bx, 0, 0, m) +=
                                    ax * inv_2zeta *
                                    scratch.v(ax - 1, ay, az, bx - 1, 0, 0, m + 1);
                        }
                    }

        for (int ax = 0; ax <= lAx; ++ax)
            for (int ay = 0; ay <= lAy; ++ay)
                for (int az = 0; az <= lAz; ++az)
                    for (int bx = 0; bx <= lBx; ++bx)
                        for (int by = 1; by <= lBy; ++by)
                        {
                            const int mlim = LT - ax - ay - az - bx - by;
                            if (mlim < 0) continue;
                            for (int m = 0; m <= mlim; ++m)
                            {
                                scratch.v(ax, ay, az, bx, by, 0, m) =
                                    WmB.y() * scratch.v(ax, ay, az, bx, by - 1, 0, m + 1);
                                if (by > 1)
                                    scratch.v(ax, ay, az, bx, by, 0, m) +=
                                        (by - 1) * inv_2beta *
                                        (scratch.v(ax, ay, az, bx, by - 2, 0, m) -
                                         rho_over_beta * scratch.v(ax, ay, az, bx, by - 2, 0, m + 1));
                                if (ay > 0)
                                    scratch.v(ax, ay, az, bx, by, 0, m) +=
                                        ay * inv_2zeta *
                                        scratch.v(ax, ay - 1, az, bx, by - 1, 0, m + 1);
                            }
                        }

        for (int ax = 0; ax <= lAx; ++ax)
            for (int ay = 0; ay <= lAy; ++ay)
                for (int az = 0; az <= lAz; ++az)
                    for (int bx = 0; bx <= lBx; ++bx)
                        for (int by = 0; by <= lBy; ++by)
                            for (int bz = 1; bz <= lBz; ++bz)
                            {
                                const int mlim = LT - ax - ay - az - bx - by - bz;
                                if (mlim < 0) continue;
                                for (int m = 0; m <= mlim; ++m)
                                {
                                    scratch.v(ax, ay, az, bx, by, bz, m) =
                                        WmB.z() * scratch.v(ax, ay, az, bx, by, bz - 1, m + 1);
                                    if (bz > 1)
                                        scratch.v(ax, ay, az, bx, by, bz, m) +=
                                            (bz - 1) * inv_2beta *
                                            (scratch.v(ax, ay, az, bx, by, bz - 2, m) -
                                             rho_over_beta * scratch.v(ax, ay, az, bx, by, bz - 2, m + 1));
                                    if (az > 0)
                                        scratch.v(ax, ay, az, bx, by, bz, m) +=
                                            az * inv_2zeta *
                                            scratch.v(ax, ay, az - 1, bx, by, bz - 1, m + 1);
                                }
                            }

        return scratch.v(lAx, lAy, lAz, lBx, lBy, lBz, 0);
    }

    // (2n-1)!! with the (-1)!! = 1 convention. Inlined so this TU doesn't
    // need to pull in gaussian.cpp (which carries the orbital-basis loader).
    int dfact(int n)
    {
        if (n <= 0) return 1;
        int r = 1;
        while (n > 0) { r *= n; n -= 2; }
        return r;
    }

    // Cartesian-component normalization 1 / √((2lx-1)!! (2ly-1)!! (2lz-1)!!).
    // Matches BasisFunctions::component_norm with the standard df argument.
    double cartesian_norm(int lx, int ly, int lz)
    {
        return 1.0 / std::sqrt(
            static_cast<double>(dfact(2 * lx - 1) * dfact(2 * ly - 1) * dfact(2 * lz - 1)));
    }

    double _3c_eri_primitive(
        const HartreeFock::PrimitivePair &ppAB,
        const int lAx, const int lAy, const int lAz,
        const int lBx, const int lBy, const int lBz,
        const Eigen::Vector3d &AB,
        const Eigen::Vector3d &centerC, const double gamma,
        const int lCx, const int lCy, const int lCz,
        const double omega = 0.0)
    {
        const int lABx = lAx + lBx;
        const int lABy = lAy + lBy;
        const int lABz = lAz + lBz;
        const int LA = lABx + lABy + lABz;
        const int LC = lCx + lCy + lCz;
        const int LT = LA + LC;

        const double zetaAB = ppAB.zeta;
        const double delta = zetaAB + gamma;
        const double rho0 = zetaAB * gamma / delta;
        // erf(ω r)/r (ω > 0): ρ → λρ everywhere, including the 1/(2δ) cross
        // term (= ρ/(2 ζ γ)), and the seed gains √λ (see _2c_eri_primitive).
        const double lam = omega > 0.0 ? omega * omega / (omega * omega + rho0) : 1.0;
        const double rho = lam * rho0;
        const double inv_2zetaAB = 0.5 / zetaAB;
        const double inv_2gamma = 0.5 / gamma;
        const double inv_2delta = lam * 0.5 / delta;
        const double rho_over_zetaAB = rho / zetaAB;
        const double rho_over_gamma = rho / gamma;

        const Eigen::Vector3d &P = ppAB.center;
        const Eigen::Vector3d PC = P - centerC;

        const double T = rho * PC.squaredNorm();
        const double prefac =
            std::sqrt(lam) *
            ppAB.prefactor *
            (2.0 * std::numbers::pi / gamma) *
            std::sqrt(zetaAB / delta);

        Eigen::Vector3d WmP = centerC - P;
        WmP *= lam * (gamma / delta);
        Eigen::Vector3d WmC = P - centerC;
        WmC *= lam * (zetaAB / delta);

        ThreeCenterScratch scratch(lABx, lABy, lABz, lCx, lCy, lCz, LT);
        double F[4 * MAX_L + 1]; // one vector Boys call, bitwise = per-order loop
        HartreeFock::Lookup::boys_vec(T, std::span<double>(F, LT + 1));
        for (int m = 0; m <= LT; ++m)
            scratch.v(0, 0, 0, 0, 0, 0, m) = prefac * F[m];

        for (int ax = 1; ax <= lABx; ++ax)
        {
            const int mlim = LT - ax;
            for (int m = 0; m <= mlim; ++m)
            {
                scratch.v(ax, 0, 0, 0, 0, 0, m) =
                    ppAB.pA.x() * scratch.v(ax - 1, 0, 0, 0, 0, 0, m) +
                    WmP.x() * scratch.v(ax - 1, 0, 0, 0, 0, 0, m + 1);
                if (ax > 1)
                    scratch.v(ax, 0, 0, 0, 0, 0, m) +=
                        (ax - 1) * inv_2zetaAB *
                        (scratch.v(ax - 2, 0, 0, 0, 0, 0, m) -
                         rho_over_zetaAB * scratch.v(ax - 2, 0, 0, 0, 0, 0, m + 1));
            }
        }

        for (int ax = 0; ax <= lABx; ++ax)
            for (int ay = 1; ay <= lABy; ++ay)
            {
                const int mlim = LT - ax - ay;
                if (mlim < 0) continue;
                for (int m = 0; m <= mlim; ++m)
                {
                    scratch.v(ax, ay, 0, 0, 0, 0, m) =
                        ppAB.pA.y() * scratch.v(ax, ay - 1, 0, 0, 0, 0, m) +
                        WmP.y() * scratch.v(ax, ay - 1, 0, 0, 0, 0, m + 1);
                    if (ay > 1)
                        scratch.v(ax, ay, 0, 0, 0, 0, m) +=
                            (ay - 1) * inv_2zetaAB *
                            (scratch.v(ax, ay - 2, 0, 0, 0, 0, m) -
                             rho_over_zetaAB * scratch.v(ax, ay - 2, 0, 0, 0, 0, m + 1));
                }
            }

        for (int ax = 0; ax <= lABx; ++ax)
            for (int ay = 0; ay <= lABy; ++ay)
                for (int az = 1; az <= lABz; ++az)
                {
                    const int mlim = LT - ax - ay - az;
                    if (mlim < 0) continue;
                    for (int m = 0; m <= mlim; ++m)
                    {
                        scratch.v(ax, ay, az, 0, 0, 0, m) =
                            ppAB.pA.z() * scratch.v(ax, ay, az - 1, 0, 0, 0, m) +
                            WmP.z() * scratch.v(ax, ay, az - 1, 0, 0, 0, m + 1);
                        if (az > 1)
                            scratch.v(ax, ay, az, 0, 0, 0, m) +=
                                (az - 1) * inv_2zetaAB *
                                (scratch.v(ax, ay, az - 2, 0, 0, 0, m) -
                                 rho_over_zetaAB * scratch.v(ax, ay, az - 2, 0, 0, 0, m + 1));
                    }
                }

        for (int ax = 0; ax <= lABx; ++ax)
            for (int ay = 0; ay <= lABy; ++ay)
                for (int az = 0; az <= lABz; ++az)
                    for (int cx = 1; cx <= lCx; ++cx)
                    {
                        const int mlim = LT - ax - ay - az - cx;
                        if (mlim < 0) continue;
                        for (int m = 0; m <= mlim; ++m)
                        {
                            scratch.v(ax, ay, az, cx, 0, 0, m) =
                                WmC.x() * scratch.v(ax, ay, az, cx - 1, 0, 0, m + 1);
                            if (cx > 1)
                                scratch.v(ax, ay, az, cx, 0, 0, m) +=
                                    (cx - 1) * inv_2gamma *
                                    (scratch.v(ax, ay, az, cx - 2, 0, 0, m) -
                                     rho_over_gamma * scratch.v(ax, ay, az, cx - 2, 0, 0, m + 1));
                            if (ax > 0)
                                scratch.v(ax, ay, az, cx, 0, 0, m) +=
                                    ax * inv_2delta *
                                    scratch.v(ax - 1, ay, az, cx - 1, 0, 0, m + 1);
                        }
                    }

        for (int ax = 0; ax <= lABx; ++ax)
            for (int ay = 0; ay <= lABy; ++ay)
                for (int az = 0; az <= lABz; ++az)
                    for (int cx = 0; cx <= lCx; ++cx)
                        for (int cy = 1; cy <= lCy; ++cy)
                        {
                            const int mlim = LT - ax - ay - az - cx - cy;
                            if (mlim < 0) continue;
                            for (int m = 0; m <= mlim; ++m)
                            {
                                scratch.v(ax, ay, az, cx, cy, 0, m) =
                                    WmC.y() * scratch.v(ax, ay, az, cx, cy - 1, 0, m + 1);
                                if (cy > 1)
                                    scratch.v(ax, ay, az, cx, cy, 0, m) +=
                                        (cy - 1) * inv_2gamma *
                                        (scratch.v(ax, ay, az, cx, cy - 2, 0, m) -
                                         rho_over_gamma * scratch.v(ax, ay, az, cx, cy - 2, 0, m + 1));
                                if (ay > 0)
                                    scratch.v(ax, ay, az, cx, cy, 0, m) +=
                                        ay * inv_2delta *
                                        scratch.v(ax, ay - 1, az, cx, cy - 1, 0, m + 1);
                            }
                        }

        for (int ax = 0; ax <= lABx; ++ax)
            for (int ay = 0; ay <= lABy; ++ay)
                for (int az = 0; az <= lABz; ++az)
                    for (int cx = 0; cx <= lCx; ++cx)
                        for (int cy = 0; cy <= lCy; ++cy)
                            for (int cz = 1; cz <= lCz; ++cz)
                            {
                                const int mlim = LT - ax - ay - az - cx - cy - cz;
                                if (mlim < 0) continue;
                                for (int m = 0; m <= mlim; ++m)
                                {
                                    scratch.v(ax, ay, az, cx, cy, cz, m) =
                                        WmC.z() * scratch.v(ax, ay, az, cx, cy, cz - 1, m + 1);
                                    if (cz > 1)
                                        scratch.v(ax, ay, az, cx, cy, cz, m) +=
                                            (cz - 1) * inv_2gamma *
                                            (scratch.v(ax, ay, az, cx, cy, cz - 2, m) -
                                             rho_over_gamma * scratch.v(ax, ay, az, cx, cy, cz - 2, m + 1));
                                    if (az > 0)
                                        scratch.v(ax, ay, az, cx, cy, cz, m) +=
                                            az * inv_2delta *
                                            scratch.v(ax, ay, az - 1, cx, cy, cz - 1, m + 1);
                                }
                            }

        return three_center_hrr_ab(
            scratch, lAx, lAy, lAz, lBx, lBy, lBz, lCx, lCy, lCz, AB);
    }

    // The AO leg's Cartesian↔spherical map C = basis._cart_to_sph is
    // block-diagonal by shell (build_cart_to_sph: each shell's block at the
    // cumulative Cartesian/spherical offsets, row-renormalized per geometry);
    // likewise the aux map T = aux.cart_to_sph by aux shell. Every transform
    // of a packed-pair or aux index therefore goes shell block by shell block
    // from the stored blocks: the dense products multiplied zeros, ~2 n³
    // flops per aux function, single threaded (docs/RI_KERNEL_PERFORMANCE.md
    // K3).
    struct ShellBlock
    {
        Eigen::Index c0, nc, s0, ns; // Cartesian and spherical offset and size
    };

    // to_cartesian false: (μν|P) packed Cartesian → spherical, X_sph = C X Cᵀ.
    // to_cartesian true: the gradient lift X_cart = Cᵀ X C. A packed column
    // stores the full symmetric matrix with off-diagonal entries multiplied by
    // in_off on unpacking and out_off on repacking (1, 1 for integrals; 0.5,
    // 2 for a pair-weighted contraction density). One thread per column.
    std::expected<Eigen::MatrixXd, std::string> transform_packed_pairs(
        const Eigen::MatrixXd &in, const HartreeFock::Basis &basis,
        bool to_cartesian, double in_off = 1.0, double out_off = 1.0)
    {
        const Eigen::MatrixXd &C = basis._cart_to_sph;
        std::vector<ShellBlock> blocks;
        Eigen::Index c0 = 0, s0 = 0;
        for (const auto &shell : basis._shells)
        {
            const auto L = static_cast<Eigen::Index>(shell._shell);
            const Eigen::Index nc = (L + 1) * (L + 2) / 2, ns = 2 * L + 1;
            blocks.push_back({c0, nc, s0, ns});
            c0 += nc, s0 += ns;
        }
        if (c0 != C.cols() || s0 != C.rows())
            return std::unexpected("transform_packed_pairs: cart_to_sph does not match the shell layout.");

        const Eigen::Index n_in = to_cartesian ? C.rows() : C.cols();
        const Eigen::Index n_out = to_cartesian ? C.cols() : C.rows();
        if (in.rows() != n_in * (n_in + 1) / 2)
            return std::unexpected("transform_packed_pairs: packed size does not match the basis.");
        const Eigen::Index ncol = in.cols();
        Eigen::MatrixXd out(n_out * (n_out + 1) / 2, ncol);
#pragma omp parallel
        {
            Eigen::MatrixXd X(n_in, n_in), Y(n_out, n_out);
#pragma omp for schedule(static)
            for (Eigen::Index P = 0; P < ncol; ++P)
            {
                const double *src = in.col(P).data();
                for (Eigen::Index mu = 0; mu < n_in; ++mu)
                {
                    for (Eigen::Index nu = 0; nu < mu; ++nu)
                        X(mu, nu) = X(nu, mu) = in_off * *src++;
                    X(mu, mu) = *src++;
                }
                for (std::size_t a = 0; a < blocks.size(); ++a)
                    for (std::size_t b = 0; b <= a; ++b)
                    {
                        const ShellBlock &A = blocks[a], &B = blocks[b];
                        const auto Ca = C.block(A.s0, A.c0, A.ns, A.nc), Cb = C.block(B.s0, B.c0, B.ns, B.nc);
                        if (to_cartesian)
                            Y.block(A.c0, B.c0, A.nc, B.nc).noalias() =
                                Ca.transpose() * X.block(A.s0, B.s0, A.ns, B.ns) * Cb;
                        else
                            Y.block(A.s0, B.s0, A.ns, B.ns).noalias() =
                                Ca * X.block(A.c0, B.c0, A.nc, B.nc) * Cb.transpose();
                    }
                double *dst = out.col(P).data();
                for (Eigen::Index p = 0; p < n_out; ++p)
                {
                    for (Eigen::Index q = 0; q < p; ++q)
                        *dst++ = out_off * Y(p, q);
                    *dst++ = Y(p, p);
                }
            }
        }
        return out;
    }

    // The aux leg: M Tᵀ (to_cartesian false, Cartesian aux columns → fitted
    // spherical) or M T (true, the gradient's lift back), T = aux.cart_to_sph,
    // identity when the aux functions are fitted Cartesian. One aux shell per
    // thread, each writing its own columns.
    Eigen::MatrixXd transform_aux_columns(const Eigen::MatrixXd &M, const HartreeFock::AuxBasis &aux,
                                          bool to_cartesian = false)
    {
        const Eigen::MatrixXd &T = aux.cart_to_sph;
        if (T.size() == 0)
            return M;
        std::vector<Eigen::Index> s0(aux.shells.size() + 1, 0);
        for (std::size_t K = 0; K < aux.shells.size(); ++K)
            s0[K + 1] = s0[K] + 2 * static_cast<Eigen::Index>(aux.shells[K]._shell) + 1;
        if (s0.back() != T.rows() || static_cast<Eigen::Index>(aux.nfunctions) != T.cols())
            return to_cartesian ? Eigen::MatrixXd(M * T) : Eigen::MatrixXd(M * T.transpose()); // not the shell layout
        Eigen::MatrixXd out(M.rows(), to_cartesian ? T.cols() : T.rows());
#pragma omp parallel for schedule(dynamic)
        for (std::size_t K = 0; K < aux.shells.size(); ++K)
        {
            const auto L = static_cast<Eigen::Index>(aux.shells[K]._shell);
            const Eigen::Index nc = (L + 1) * (L + 2) / 2, ns = 2 * L + 1;
            const auto c0 = static_cast<Eigen::Index>(aux.offsets[K]);
            const auto TK = T.block(s0[K], c0, ns, nc);
            if (to_cartesian)
                out.middleCols(c0, nc).noalias() = M.middleCols(s0[K], ns) * TK;
            else
                out.middleCols(s0[K], ns).noalias() = M.middleCols(c0, nc) * TK.transpose();
        }
        return out;
    }

    // Apply the metric factor to every row of `rows` (packed pair × aux):
    // second false gives the fitted factors B = J L^{-T} (pruned eigen form
    // J Tᵀ), second true the gradient's X = B L^{-1} (B T). Never forms
    // V^{-1}: a Cartesian JKFIT metric has cond ~1e12 and the explicit inverse
    // put the RI-JK gradient 2e-6 Ha/Bohr off its own energy FD (water,
    // def2-universal-JKFIT); triangular solves match it. Rows are independent,
    // so a fixed-size row chunk per thread (docs/RI_KERNEL_PERFORMANCE.md K4):
    // the serial solves held three of four threads idle.
    Eigen::MatrixXd apply_metric_to_rows(const Eigen::MatrixXd &rows,
                                         const HartreeFock::Correlation::RI::MetricFactorization &metric,
                                         bool second)
    {
        using Method = HartreeFock::Correlation::RI::MetricFactorization::Method;
        const Eigen::MatrixXd &T = metric.transform;
        const bool eig = metric.method == Method::Eigen;
        const Eigen::Index ncol = eig ? (second ? T.cols() : T.rows()) : rows.cols();
        Eigen::MatrixXd out(rows.rows(), ncol);
        constexpr Eigen::Index kChunk = 256;
#pragma omp parallel for schedule(dynamic)
        for (Eigen::Index r0 = 0; r0 < rows.rows(); r0 += kChunk)
        {
            const Eigen::Index len = std::min(kChunk, rows.rows() - r0);
            const auto R = rows.middleRows(r0, len);
            if (eig)
            {
                if (second)
                    out.middleRows(r0, len).noalias() = R * T;
                else
                    out.middleRows(r0, len).noalias() = R * T.transpose();
                continue;
            }
            Eigen::MatrixXd t = R.transpose();
            if (second)
                T.triangularView<Eigen::Lower>().transpose().solveInPlace(t); // (R L^{-1})ᵀ = L^{-T} Rᵀ
            else
                T.triangularView<Eigen::Lower>().solveInPlace(t); // (R L^{-T})ᵀ = L^{-1} Rᵀ
            out.middleRows(r0, len) = t.transpose();
        }
        return out;
    }

    // A symmetric density as D = U diag(s) Uᵀ over its eigenvalues above 1e-12
    // of the largest (exact zeros for C_occ C_occᵀ, so the rank is n_occ for
    // an SCF density). B2 (docs/ERI_FOCK_BLAS_SCOPE.md): products with D then
    // cost rank/nb of the dense form. False when D is not symmetric or is
    // zero; the caller takes the dense form.
    bool symmetric_low_rank(const Eigen::MatrixXd &D, Eigen::MatrixXd &U, Eigen::VectorXd &s)
    {
        const double scale = D.cwiseAbs().maxCoeff();
        if (scale == 0.0 || (D - D.transpose()).cwiseAbs().maxCoeff() > 1e-12 * scale)
            return false;
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(0.5 * (D + D.transpose()));
        const Eigen::VectorXd &lam = eig.eigenvalues();
        const double cut = 1e-12 * lam.cwiseAbs().maxCoeff();
        std::vector<Eigen::Index> kept;
        for (Eigen::Index k = 0; k < lam.size(); ++k)
            if (std::abs(lam(k)) > cut)
                kept.push_back(k);
        const auto rank = static_cast<Eigen::Index>(kept.size());
        U.resize(D.rows(), rank);
        s.resize(rank);
        for (Eigen::Index c = 0; c < rank; ++c)
        {
            U.col(c) = eig.eigenvectors().col(kept[c]);
            s(c) = lam(kept[c]);
        }
        return true;
    }
} // namespace

namespace HartreeFock::Correlation::RI
{
    // A primitive under `kernel`: erf (long range) is the primitive at ω,
    // erfc (short range) is Coulomb minus long range.
    template <class Prim>
    double kernel_primitive(HartreeFock::ERIKernel kernel, double omega, const Prim &prim)
    {
        switch (kernel)
        {
        case HartreeFock::ERIKernel::LongRange:
            return omega > 0.0 ? prim(omega) : 0.0;
        case HartreeFock::ERIKernel::ShortRange:
            return omega > 0.0 ? prim(0.0) - prim(omega) : prim(0.0);
        default:
            return prim(0.0);
        }
    }

    namespace
    {
        // One contracted (μν|c) element, primitive by primitive: the path the
        // shell blocks replaced, kept for a block the kernel declines (an
        // orbital pair past its L table) and as the reference the block
        // kernel is gated on (planck-ri-3c-eri).
        double element_3c(const HartreeFock::ContractedView &a, const HartreeFock::ContractedView &b,
                          const HartreeFock::Shell &shellC, const Eigen::Vector3i &lc,
                          HartreeFock::ERIKernel kernel, double omega)
        {
            const HartreeFock::ShellPair sp(a, b);
            const double normC = cartesian_norm(lc[0], lc[1], lc[2]);
            double value = 0.0;
            for (const auto &pp : sp.primitive_pairs)
                for (Eigen::Index ic = 0; ic < shellC._primitives.size(); ++ic)
                    value += pp.coeff_product * shellC._coefficients(ic) * shellC._normalizations(ic) * normC *
                             kernel_primitive(kernel, omega, [&](double w)
                                              { return _3c_eri_primitive(
                                                    pp, a._cartesian[0], a._cartesian[1], a._cartesian[2],
                                                    b._cartesian[0], b._cartesian[1], b._cartesian[2], sp.R,
                                                    shellC._center, shellC._primitives(ic), lc[0], lc[1], lc[2],
                                                    w); });
            return value;
        }
    }

    std::expected<Eigen::MatrixXd, std::string> compute_2c_eri(
        const AuxBasis &aux, HartreeFock::ERIKernel kernel, double omega)
    {
        const std::size_t n = aux.nfunctions;
        Eigen::MatrixXd V = Eigen::MatrixXd::Zero(n, n);

        if (n == 0)
            return V;

        // Pre-build per-shell Cartesian component orderings to avoid recomputing
        // inside the K-L double loop.
        const std::size_t nshells = aux.shells.size();
        std::vector<std::vector<Eigen::Vector3i>> shell_components(nshells);
        for (std::size_t s = 0; s < nshells; ++s)
        {
            const unsigned L = static_cast<unsigned>(aux.shells[s]._shell);
            shell_components[s] = BasisFunctions::_cartesian_shell_order(L);
        }

        // One contracted (P|Q) element, primitive by primitive: the fallback
        // for a block the kernel declines. Each Shell._coefficients already
        // has the contracted norm folded in (Norm Factors gotcha);
        // _normalizations holds the per-primitive angular-dependent norm.
        const auto element_2c = [&](const Shell &shP, const Eigen::Vector3i &a,
                                    const Shell &shQ, const Eigen::Vector3i &b)
        {
            double val = 0.0;
            for (Eigen::Index ia = 0; ia < shP._primitives.size(); ++ia)
                for (Eigen::Index ib = 0; ib < shQ._primitives.size(); ++ib)
                    val += shP._coefficients(ia) * shQ._coefficients(ib) *
                           shP._normalizations(ia) * shQ._normalizations(ib) *
                           kernel_primitive(kernel, omega, [&](double w)
                                            { return _2c_eri_primitive(shP._center, shP._primitives(ia),
                                                                       shQ._center, shQ._primitives(ib),
                                                                       a[0], a[1], a[2], b[0], b[1], b[2], w); });
            return val * cartesian_norm(a[0], a[1], a[2]) * cartesian_norm(b[0], b[1], b[2]);
        };

        // Symmetric build over shell blocks (P 1|Q 1), K ≤ L (ri_block.h).
        // Iteration K writes blocks (K, L≥K) and their mirrors (L, K):
        // disjoint across K, so threads never share an element and the result
        // is thread-count invariant.
        const HartreeFock::Basis no_orbitals{};
        const block::Layout layout(no_orbitals, aux);
#pragma omp parallel
        {
            HartreeFock::Integrals::HgpBlockKernel kern;
            kern.allow_attenuated = true;
#pragma omp for schedule(dynamic)
            for (std::size_t K = 0; K < nshells; ++K)
            {
                const std::size_t off_K = aux.offsets[K];
                const auto &compP = shell_components[K];
                for (std::size_t L = K; L < nshells; ++L)
                {
                    const std::size_t off_L = aux.offsets[L];
                    const auto &compQ = shell_components[L];
                    const auto req = layout.request_2c(K, L, kernel, omega);
                    const bool blocked = kern.prepare(req);
                    for (std::size_t p = 0; p < compP.size(); ++p)
                        for (std::size_t q = (K == L ? p : 0); q < compQ.size(); ++q)
                        {
                            const double val = blocked ? kern.value(p, 0, q, 0)
                                                       : element_2c(aux.shells[K], compP[p], aux.shells[L], compQ[q]);
                            V(off_K + p, off_L + q) = val;
                            V(off_L + q, off_K + p) = val;
                        }
                }
            }
        }

        if (aux.cart_to_sph.size()) // T V Tᵀ = ((V Tᵀ)ᵀ Tᵀ)ᵀ, both legs by shell block
            return Eigen::MatrixXd(transform_aux_columns(Eigen::MatrixXd(transform_aux_columns(V, aux).transpose()), aux).transpose());
        return V;
    }

    std::expected<MetricFactorization, std::string> factorize_2c_metric(
        const Eigen::MatrixXd &metric,
        double lindep)
    {
        if (metric.rows() != metric.cols())
            return std::unexpected("factorize_2c_metric: metric must be square.");
        if (!(lindep > 0.0))
            return std::unexpected("factorize_2c_metric: lindep must be positive.");

        if (metric.size() == 0)
            return MetricFactorization{};

        const Eigen::MatrixXd metric_asym = metric - metric.transpose();
        const Eigen::MatrixXd metric_abs = metric.cwiseAbs();
        const double asym = metric_asym.cwiseAbs().maxCoeff();
        const double scale = std::max(1.0, metric_abs.maxCoeff());
        if (asym > 1e-10 * scale)
            return std::unexpected("factorize_2c_metric: metric is not symmetric.");

        Eigen::LLT<Eigen::MatrixXd> llt(metric);
        if (llt.info() == Eigen::Success)
        {
            MetricFactorization out;
            out.method = MetricFactorization::Method::Cholesky;
            out.transform = llt.matrixL();
            return out;
        }

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(metric);
        if (es.info() != Eigen::Success)
            return std::unexpected("factorize_2c_metric: eigenvalue decomposition failed.");

        const auto &evals = es.eigenvalues();
        const auto &evecs = es.eigenvectors();
        int nkeep = 0;
        for (Eigen::Index i = 0; i < evals.size(); ++i)
            if (evals(i) > lindep)
                ++nkeep;
        if (nkeep == 0)
            return std::unexpected("factorize_2c_metric: no auxiliary modes survived lindep threshold.");

        MetricFactorization out;
        out.method = MetricFactorization::Method::Eigen;
        out.transform.resize(nkeep, metric.rows());
        out.eigenvalues_kept.resize(nkeep);
        out.kept_indices.resize(nkeep);

        int row = 0;
        for (Eigen::Index i = 0; i < evals.size(); ++i)
        {
            if (evals(i) <= lindep)
                continue;
            out.eigenvalues_kept(row) = evals(i);
            out.kept_indices(row) = static_cast<int>(i);
            out.transform.row(row) = evecs.col(i).transpose() / std::sqrt(evals(i));
            ++row;
        }

        return out;
    }

    // Single invalidation point for every RI cache. All of them (aux basis,
    // 2-center metric, its factorization, 3-center tensor, fitted factors)
    // depend on the geometry, the orbital basis, the auxiliary basis and
    // ri_lindep, so when the key they were built for no longer matches
    // (Calculator::ri_cache_key), clear them all and restamp.
    // ensure_ri_3c_ready calls ensure_ri_metric_ready first, so placing this at
    // the top of the metric path covers both entry points. In the common case
    // (nothing changed) it is a cheap compare and a no-op.
    void ri_invalidate_if_key_changed(HartreeFock::Calculator &calculator)
    {
        CacheKey key = calculator.ri_cache_key();
        if (key == calculator._ri_cache_key)
            return;

        calculator._ri_aux_basis.reset();
        calculator._ri_j2c.resize(0, 0);
        calculator._ri_metric_factor.reset();
        calculator._ri_j3c.resize(0, 0);
        calculator._ri_pair_factors.resize(0, 0);
        calculator._ri_pair_factors_attenuated.clear();
        calculator._ri_cache_key = std::move(key);
    }

    std::expected<void, std::string> ensure_ri_metric_ready(
        HartreeFock::Calculator &calculator)
    {
        const auto &opts = calculator._mp2;
        // Two independent consumers can want the fitted cache: RI-MP2
        // (mp2_use_ri) and the RI-JK SCF/KS Fock build (scf_ri_jk). They share
        // one auxiliary basis, so either one is sufficient reason to prepare it.
        if (!opts.use_ri && !calculator._scf._ri_jk)
            return std::unexpected("ensure_ri_metric_ready: RI is disabled (set mp2_use_ri or scf_ri_jk).");
        if (opts.ri_basis_name.empty())
            return std::unexpected("ensure_ri_metric_ready: mp2_ri_basis must be set when mp2_use_ri or scf_ri_jk is true.");

        ri_invalidate_if_key_changed(calculator);

        if (!calculator._ri_aux_basis)
        {
            const std::string file_name = opts.ri_basis_path + "/" + opts.ri_basis_name;
            auto aux_res = HartreeFock::BasisFunctions::read_ri_basis(
                file_name, calculator._molecule);
            if (!aux_res)
                return std::unexpected("ensure_ri_metric_ready: " + aux_res.error());
            // The fitted aux follows the orbital basis (docs/RI_SPHERICAL_AUX.md).
            // The fit is invariant to the row scale of this map, so the bare
            // per-shell blocks serve; only their span (pure harmonics) matters.
            if (calculator._shells._spherical)
            {
                std::size_t n_sph = 0;
                for (const auto &sh : aux_res->shells)
                    n_sph += 2 * static_cast<std::size_t>(sh._shell) + 1;
                Eigen::MatrixXd T = Eigen::MatrixXd::Zero(
                    static_cast<Eigen::Index>(n_sph), static_cast<Eigen::Index>(aux_res->nfunctions));
                Eigen::Index row = 0;
                for (std::size_t K = 0; K < aux_res->shells.size(); ++K)
                {
                    const int L = static_cast<int>(aux_res->shells[K]._shell);
                    auto block = BasisFunctions::cart_to_sph_block(L);
                    if (!block)
                        return std::unexpected("ensure_ri_metric_ready: aux shell: " + block.error());
                    T.block(row, static_cast<Eigen::Index>(aux_res->offsets[K]),
                            block->rows(), block->cols()) = *block;
                    row += block->rows();
                }
                aux_res->cart_to_sph = std::move(T);
            }
            calculator._ri_aux_basis =
                std::make_shared<HartreeFock::AuxBasis>(std::move(*aux_res));
        }

        if (calculator._ri_j2c.rows() == 0 || calculator._ri_j2c.cols() == 0)
        {
            auto metric_res = compute_2c_eri(*calculator._ri_aux_basis);
            if (!metric_res)
                return std::unexpected("ensure_ri_metric_ready: " + metric_res.error());
            calculator._ri_j2c = std::move(*metric_res);
        }

        if (!calculator._ri_metric_factor)
        {
            auto fac_res = factorize_2c_metric(calculator._ri_j2c, opts.ri_lindep);
            if (!fac_res)
                return std::unexpected("ensure_ri_metric_ready: " + fac_res.error());
            calculator._ri_metric_factor =
                std::make_shared<MetricFactorization>(std::move(*fac_res));
        }

        return {};
    }

    namespace
    {
        // (μν|P) on Cartesian legs throughout: packed Cartesian AO pair ×
        // Cartesian aux function. compute_3c_eri takes it to the working
        // basis and the fitted aux; the fitted derivative Fock, whose output
        // is Cartesian, uses it as is. The aux basis must be loaded.
        Eigen::MatrixXd compute_3c_eri_cartesian(const HartreeFock::Calculator &calculator,
                                                 HartreeFock::ERIKernel kernel, double omega)
        {
        const std::size_t n_cart = calculator._shells.nbasis();
        Eigen::MatrixXd j3c_cart(
            static_cast<Eigen::Index>(n_cart * (n_cart + 1) / 2),
            static_cast<Eigen::Index>(calculator._ri_aux_basis->nfunctions));
        j3c_cart.setZero();

        // Shell blocks (ri_block.h): one primitive pass per (orbital shell
        // pair, aux shell) gives every component. Each aux shell fills its
        // own columns: threads never share an element. Under MPI each rank
        // fills its own shells and the sum below completes the tensor (the
        // other columns are still zero).
        const auto &aux = *calculator._ri_aux_basis;
        const block::Layout layout(calculator._shells, aux);
        const HartreeFock::Mpi::Stripe stripe;
#pragma omp parallel
        {
            HartreeFock::Integrals::HgpBlockKernel kern;
            kern.allow_attenuated = true;
#pragma omp for schedule(dynamic)
            for (std::size_t K = 0; K < aux.shells.size(); ++K)
            {
                if (!stripe.owns(K))
                    continue;
                for (std::size_t p = 0; p < layout.ao_pairs.size(); ++p)
                {
                    const auto &A = layout.ao[layout.ao_pairs[p].a].views;
                    const auto &B = layout.ao[layout.ao_pairs[p].b].views;
                    const auto &C = layout.aux[K];
                    const auto req = layout.request_3c(p, K, kernel, omega);
                    const bool blocked = kern.prepare(req);
                    for (std::size_t ca = 0; ca < A.size(); ++ca)
                        for (std::size_t cb = 0; cb < B.size(); ++cb)
                        {
                            const std::size_t mu = A[ca]->_index, nu = B[cb]->_index;
                            if (A.data() == B.data() && nu > mu)
                                continue; // diagonal shell pair: μ ≥ ν once
                            const auto row = static_cast<Eigen::Index>(pair_index(nu, mu));
                            for (std::size_t cc = 0; cc < C.size(); ++cc)
                                j3c_cart(row, static_cast<Eigen::Index>(aux.offsets[K] + cc)) =
                                    blocked ? kern.value(ca, cb, cc, 0)
                                            : element_3c(*A[ca], *B[cb], aux.shells[K], C[cc]->_cartesian,
                                                         kernel, omega);
                        }
                }
            }
        }
        sum_over_ranks(j3c_cart);
        return j3c_cart;
        }
    }

    std::expected<Eigen::MatrixXd, std::string> compute_3c_eri(
        const HartreeFock::Calculator &calculator, HartreeFock::ERIKernel kernel, double omega)
    {
        if (!calculator._mp2.use_ri && !calculator._scf._ri_jk)
            return std::unexpected("compute_3c_eri: RI is disabled (set mp2_use_ri or scf_ri_jk).");
        if (!calculator._ri_aux_basis)
            return std::unexpected("compute_3c_eri: RI auxiliary basis is not loaded.");
        const auto &aux = *calculator._ri_aux_basis;
        Eigen::MatrixXd j3c = compute_3c_eri_cartesian(calculator, kernel, omega);
        if (calculator._shells._spherical)
        {
            if (calculator._shells._cart_to_sph.size() == 0)
                return std::unexpected("compute_3c_eri: spherical basis requested but cart_to_sph is empty.");
            auto sph = transform_packed_pairs(j3c, calculator._shells, false);
            if (!sph)
                return std::unexpected("compute_3c_eri: " + sph.error());
            j3c = std::move(*sph);
        }
        return transform_aux_columns(j3c, aux);
    }

    std::array<double, 9> compute_3c_deriv_elem(
        const HartreeFock::ShellPair &spAB,
        int lAx, int lAy, int lAz,
        int lBx, int lBy, int lBz,
        const HartreeFock::Shell &shellC,
        int lCx, int lCy, int lCz,
        HartreeFock::ERIKernel kernel, double omega)
    {
        std::array<double, 9> result{}; // zero-initialized

        // Which primitive exponent (if any) weights the contraction by 2ζ for a
        // derivative raise term: None (plain, the lower term), or the μ / ν / aux
        // primitive. The μ and ν exponents (alpha, beta) are per-pair; the aux
        // exponent varies per aux primitive, so its weight lives inside the ic
        // loop.
        enum class Weight { None, A, B, C };

        // Contracted (μν|Q) at explicit Cartesian momenta. Folds the aux
        // Cartesian norm (normC) the energy loop in compute_3c_eri applies; normC
        // depends only on (cx,cy,cz). The μ/ν orbital norms are NOT applied at
        // this level (they live in coeff_product / the OS primitive convention),
        // so the 2ζ raise acts on the bare angular part — exactly the
        // translational derivative identity. 3-center analog of the 4-center
        // nceri / wceri_{A,B,C} helpers.
        // The aux basis function's Cartesian normalization is fixed at its
        // ORIGINAL momenta (lCx,lCy,lCz) — it is the normalization of the
        // contracted d/f/… function, not of the raised/lowered angular part the
        // derivative recurrence walks through. Recomputing it from the raised
        // (cx,cy,cz) inside contract is wrong for the aux raise/lower (e.g. a
        // d-aux raised to f uses cartesian_norm(3,0,0) instead of the correct
        // cartesian_norm(2,0,0)) — it silently broke the Σ_center=0 identity for
        // p/d-aux elements. Fix it here, once.
        const double normC = cartesian_norm(lCx, lCy, lCz);

        auto contract = [&](int ax, int ay, int az,
                            int bx, int by, int bz,
                            int cx, int cy, int cz,
                            Weight w) -> double
        {
            double value = 0.0;
            for (const auto &ppAB : spAB.primitive_pairs)
            {
                const double wAB = (w == Weight::A)   ? (2.0 * ppAB.alpha)
                                   : (w == Weight::B) ? (2.0 * ppAB.beta)
                                                      : 1.0;
                for (Eigen::Index ic = 0; ic < shellC._primitives.size(); ++ic)
                {
                    const double wC = (w == Weight::C)
                                          ? (2.0 * shellC._primitives(ic))
                                          : 1.0;
                    value += wAB * wC * ppAB.coeff_product *
                             shellC._coefficients(ic) *
                             shellC._normalizations(ic) *
                             normC *
                             kernel_primitive(kernel, omega, [&](double w)
                                              { return _3c_eri_primitive(
                                                    ppAB, ax, ay, az, bx, by, bz, spAB.R,
                                                    shellC._center, shellC._primitives(ic),
                                                    cx, cy, cz, w); });
                }
            }
            return value;
        };

        for (int q = 0; q < 3; ++q)
        {
            // Centre μ (A): d/dA_q = 2α·(lA+ê_q) − lAq·(lA−ê_q).
            {
                const int lAq = (q == 0 ? lAx : q == 1 ? lAy : lAz);
                double d = contract(lAx + (q == 0), lAy + (q == 1), lAz + (q == 2),
                                    lBx, lBy, lBz, lCx, lCy, lCz, Weight::A);
                if (lAq > 0)
                    d -= static_cast<double>(lAq) *
                         contract(lAx - (q == 0), lAy - (q == 1), lAz - (q == 2),
                                  lBx, lBy, lBz, lCx, lCy, lCz, Weight::None);
                result[0 * 3 + q] = d;
            }
            // Centre ν (B): d/dB_q = 2β·(lB+ê_q) − lBq·(lB−ê_q).
            {
                const int lBq = (q == 0 ? lBx : q == 1 ? lBy : lBz);
                double d = contract(lAx, lAy, lAz,
                                    lBx + (q == 0), lBy + (q == 1), lBz + (q == 2),
                                    lCx, lCy, lCz, Weight::B);
                if (lBq > 0)
                    d -= static_cast<double>(lBq) *
                         contract(lAx, lAy, lAz,
                                  lBx - (q == 0), lBy - (q == 1), lBz - (q == 2),
                                  lCx, lCy, lCz, Weight::None);
                result[1 * 3 + q] = d;
            }
            // Centre aux (C): d/dC_q = 2γ·(lC+ê_q) − lCq·(lC−ê_q).
            {
                const int lCq = (q == 0 ? lCx : q == 1 ? lCy : lCz);
                double d = contract(lAx, lAy, lAz, lBx, lBy, lBz,
                                    lCx + (q == 0), lCy + (q == 1), lCz + (q == 2),
                                    Weight::C);
                if (lCq > 0)
                    d -= static_cast<double>(lCq) *
                         contract(lAx, lAy, lAz, lBx, lBy, lBz,
                                  lCx - (q == 0), lCy - (q == 1), lCz - (q == 2),
                                  Weight::None);
                result[2 * 3 + q] = d;
            }
        }

        return result;
    }

    namespace
    {
        // Every 3-center derivative element (μν|P)' of one aux shell K: each
        // AO pair (μ ≥ ν once on a diagonal shell pair) × each component cc of
        // K. fn(cc, mu, nu, atomA, atomB, d) gets the unpacked AO indices
        // (μ on leg A, ν on leg B), their atoms and the 9 components
        // ([leg][axis], legs μ, ν, aux). Shell blocks (ri_block.h): one
        // primitive pass per (orbital shell pair, aux shell); a block the
        // kernel declines takes compute_3c_deriv_elem per element.
        template <typename Fn>
        void visit_3c_deriv_shell(const block::Layout &layout, const HartreeFock::Shell &shellC, std::size_t K,
                                  HartreeFock::Integrals::HgpDerivBlockKernel &kern, HartreeFock::ERIKernel kernel,
                                  double omega, Fn &&fn)
        {
            std::array<double, 12> out{};
            const auto &C = layout.aux[K];
            for (std::size_t p = 0; p < layout.ao_pairs.size(); ++p)
            {
                const auto &A = layout.ao[layout.ao_pairs[p].a].views;
                const auto &B = layout.ao[layout.ao_pairs[p].b].views;
                const auto req = layout.request_3c(p, K, kernel, omega); // the kernel keeps &req
                const bool blocked = kern.prepare(req);
                for (std::size_t ca = 0; ca < A.size(); ++ca)
                    for (std::size_t cb = 0; cb < B.size(); ++cb)
                    {
                        const std::size_t mu = A[ca]->_index, nu = B[cb]->_index;
                        if (A.data() == B.data() && nu > mu)
                            continue; // diagonal shell pair: μ ≥ ν once
                        const HartreeFock::ShellPair *element = nullptr;
                        std::optional<HartreeFock::ShellPair> fallback;
                        if (!blocked)
                            element = &fallback.emplace(*A[ca], *B[cb]);
                        for (std::size_t cc = 0; cc < C.size(); ++cc)
                        {
                            std::array<double, 9> d;
                            if (blocked)
                            {
                                kern.deriv(ca, cb, cc, 0, out);
                                std::copy_n(out.begin(), 9, d.begin());
                            }
                            else
                            {
                                const auto &lc = C[cc]->_cartesian;
                                d = compute_3c_deriv_elem(
                                    *element, A[ca]->_cartesian[0], A[ca]->_cartesian[1], A[ca]->_cartesian[2],
                                    B[cb]->_cartesian[0], B[cb]->_cartesian[1], B[cb]->_cartesian[2], shellC,
                                    lc[0], lc[1], lc[2], kernel, omega);
                            }
                            fn(cc, mu, nu, A[ca]->_shell->_atom_index, B[cb]->_shell->_atom_index, d);
                        }
                    }
            }
        }

        // The one loop over every 3-center derivative element (μν|Q)': each aux
        // Cartesian component × each AO pair (μ≥ν). fn(K, row, aux_col, atomA,
        // atomB, atomC, d) receives the aux shell K, the packed pair row, the
        // aux column, the atoms the three legs sit on and the 9 components
        // ([leg][axis]). compute_3c_eri_deriv scatters through it;
        // build_ri_two_electron_gradient contracts through it without storing
        // anything.
        //
        // Threaded over aux shells: fn runs concurrently for different K, so it
        // must write only K-owned storage (aux_col belongs to K; a reduction
        // keeps one partial per K and sums them in K order, which keeps the
        // result independent of the thread count).
        // Only shells stripe.owns(K) are visited: a caller passing the rank's
        // Stripe must sum its result over ranks; Stripe{0, 1} visits all.
        template <typename Fn>
        std::expected<void, std::string> for_each_3c_deriv(
            const HartreeFock::Calculator &calculator, const HartreeFock::Mpi::Stripe &stripe, Fn &&fn,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb, double omega = 0.0)
        {
            if (!calculator._ri_aux_basis)
                return std::unexpected("RI 3-center derivative: RI auxiliary basis is not loaded.");
            const auto &aux = *calculator._ri_aux_basis;
            const block::Layout layout(calculator._shells, aux);
#pragma omp parallel
            {
                HartreeFock::Integrals::HgpDerivBlockKernel kern;
                kern.allow_attenuated = true;
#pragma omp for schedule(dynamic)
                for (std::size_t K = 0; K < aux.shells.size(); ++K)
                {
                    if (!stripe.owns(K))
                        continue;
                    const auto &shellC = aux.shells[K];
                    visit_3c_deriv_shell(
                        layout, shellC, K, kern, kernel, omega,
                        [&](std::size_t cc, std::size_t mu, std::size_t nu, std::size_t atomA, std::size_t atomB,
                            const std::array<double, 9> &d)
                        {
                            const std::size_t hi = std::max(mu, nu), lo = std::min(mu, nu);
                            fn(K, static_cast<Eigen::Index>(hi * (hi + 1) / 2 + lo),
                               static_cast<Eigen::Index>(aux.offsets[K] + cc), atomA, atomB,
                               static_cast<std::size_t>(shellC._atom_index), d);
                        });
                }
            }
            return {};
        }

        // The ip1 block pass (docs/RI_JK_HESSIAN.md, the ip1 block): per aux
        // shell K, ip1[3 cc + q](μ, ν) = ∂/∂μ_q (μν|P), P = offsets[K] + cc,
        // the derivative on the bra function only, as a full nb × nb Cartesian
        // matrix (PySCF's int3c2e_ip1). Filled from the kernel's A leg at
        // (μ, ν) and its B leg at (ν, μ); every element is written, so the
        // buffer is reused across K without zeroing. For x = (atom a, q):
        //   ∂_x (μν|P) = [μ on a] ip1(μ,ν) + [ν on a] ip1(ν,μ)   (orbital legs)
        //              − [P on a] (ip1(μ,ν) + ip1(ν,μ))         (aux leg, by
        //                translational invariance; the unit partner is fixed).
        // fn(K, ip1) runs concurrently for different K: same threading and
        // stripe contract as for_each_3c_deriv. Each thread holds 3·nb²·|K|.
        // One aux shell's ip1 block (layout below), into a reused buffer.
        void fill_ip1_block(const block::Layout &layout, const HartreeFock::AuxBasis &aux, std::size_t K,
                            Eigen::Index nb, HartreeFock::Integrals::HgpDerivBlockKernel &kern,
                            std::vector<Eigen::MatrixXd> &ip1)
        {
            ip1.resize(3 * layout.aux[K].size(), Eigen::MatrixXd(nb, nb));
            visit_3c_deriv_shell(layout, aux.shells[K], K, kern, HartreeFock::ERIKernel::Coulomb, 0.0,
                                 [&](std::size_t cc, std::size_t mu, std::size_t nu, std::size_t, std::size_t,
                                     const std::array<double, 9> &d)
                                 {
                                     const auto m = static_cast<Eigen::Index>(mu), n = static_cast<Eigen::Index>(nu);
                                     for (int q = 0; q < 3; ++q)
                                     {
                                         ip1[3 * cc + q](m, n) = d[q];
                                         ip1[3 * cc + q](n, m) = d[3 + q];
                                     }
                                 });
        }

        template <typename Fn>
        std::expected<void, std::string> for_each_3c_ip1_block(
            const HartreeFock::Calculator &calculator, const HartreeFock::Mpi::Stripe &stripe, Fn &&fn)
        {
            if (!calculator._ri_aux_basis)
                return std::unexpected("RI 3-center ip1 block: RI auxiliary basis is not loaded.");
            const auto &aux = *calculator._ri_aux_basis;
            const block::Layout layout(calculator._shells, aux);
            const auto nb = static_cast<Eigen::Index>(calculator._shells.nbasis());
#pragma omp parallel
            {
                HartreeFock::Integrals::HgpDerivBlockKernel kern;
                std::vector<Eigen::MatrixXd> ip1;
#pragma omp for schedule(dynamic)
                for (std::size_t K = 0; K < aux.shells.size(); ++K)
                {
                    if (!stripe.owns(K))
                        continue;
                    fill_ip1_block(layout, aux, K, nb, kern, ip1);
                    fn(K, std::as_const(ip1));
                }
            }
            return {};
        }

        // The one loop over every 2-center metric derivative element (P|Q)'.
        // fn(K, r, c, atomP, atomQ, d), d = [center][axis]; row r belongs to
        // aux shell K. Threaded over K with the same contract as
        // for_each_3c_deriv: fn writes only K-owned storage.
        template <typename Fn>
        std::expected<void, std::string> for_each_2c_deriv(
            const HartreeFock::Calculator &calculator, const HartreeFock::Mpi::Stripe &stripe, Fn &&fn,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb, double omega = 0.0)
        {
            if (!calculator._ri_aux_basis)
                return std::unexpected("RI 2-center derivative: RI auxiliary basis is not loaded.");
            // Cartesian components on both legs, even for a spherical aux basis:
            // callers lift to the fitted space (build_ri_two_electron_gradient).
            const HartreeFock::AuxBasis &aux = *calculator._ri_aux_basis;

            // Shell blocks (P 1|Q 1) (ri_block.h): d/dP is the block kernel's
            // A leg, d/dQ its C leg; a declined block goes per element.
            const std::size_t nshells = aux.shells.size();
            const HartreeFock::Basis no_orbitals{};
            const block::Layout layout(no_orbitals, aux);
#pragma omp parallel
            {
                HartreeFock::Integrals::HgpDerivBlockKernel kern;
                kern.allow_attenuated = true;
                std::array<double, 12> out{};
#pragma omp for schedule(dynamic)
                for (std::size_t K = 0; K < nshells; ++K)
                {
                    if (!stripe.owns(K))
                        continue;
                    const auto &shP = aux.shells[K];
                    const auto &compP = layout.aux[K];
                    for (std::size_t Lsh = 0; Lsh < nshells; ++Lsh)
                    {
                        const auto &shQ = aux.shells[Lsh];
                        const auto &compQ = layout.aux[Lsh];
                        const auto req = layout.request_2c(K, Lsh, kernel, omega);
                        const bool blocked = kern.prepare(req);
                        for (std::size_t p = 0; p < compP.size(); ++p)
                            for (std::size_t q = 0; q < compQ.size(); ++q)
                            {
                                std::array<double, 6> d;
                                if (blocked)
                                {
                                    kern.deriv(p, 0, q, 0, out);
                                    d = {out[0], out[1], out[2], out[6], out[7], out[8]};
                                }
                                else
                                {
                                    const auto &a = compP[p]->_cartesian, &b = compQ[q]->_cartesian;
                                    d = compute_2c_deriv_elem(shP, a[0], a[1], a[2], shQ, b[0], b[1], b[2],
                                                              kernel, omega);
                                }
                                fn(K, static_cast<Eigen::Index>(aux.offsets[K] + p),
                                   static_cast<Eigen::Index>(aux.offsets[Lsh] + q),
                                   shP._atom_index, shQ._atom_index, d);
                            }
                    }
                }
            }
            return {};
        }

        // Second derivatives (docs/RI_JK_HESSIAN.md, second-derivative loops): the loops
        // above one order up, on HgpDeriv2BlockKernel. The unit function on
        // the aux centre has exponent 0, so its derivatives vanish and the
        // kernel's A, B, C legs are the whole answer. Coulomb only, and there
        // is no per-element fallback: a block the kernel declines is an error.
        //
        // 3c: fn(K, row, col, atomA, atomB, atomC, d), d[9 (3s + p) + 3t + q]
        // = ∂²(μν|P)/∂(leg s, axis p)∂(leg t, axis q), legs μ, ν, aux.
        // Same threading contract as for_each_3c_deriv.
        template <typename Fn>
        std::expected<void, std::string> for_each_3c_deriv2(
            const HartreeFock::Calculator &calculator, const HartreeFock::Mpi::Stripe &stripe, Fn &&fn)
        {
            if (!calculator._ri_aux_basis)
                return std::unexpected("RI 3-center second derivative: RI auxiliary basis is not loaded.");
            const auto &aux = *calculator._ri_aux_basis;
            const block::Layout layout(calculator._shells, aux);
            bool declined = false;
#pragma omp parallel
            {
                HartreeFock::Integrals::HgpDeriv2BlockKernel kern;
                std::array<double, 81> out{};
#pragma omp for schedule(dynamic)
                for (std::size_t K = 0; K < aux.shells.size(); ++K)
                {
                    if (!stripe.owns(K))
                        continue;
                    const auto &C = layout.aux[K];
                    const std::size_t atomC = static_cast<std::size_t>(aux.shells[K]._atom_index);
                    for (std::size_t p = 0; p < layout.ao_pairs.size(); ++p)
                    {
                        const auto &A = layout.ao[layout.ao_pairs[p].a].views;
                        const auto &B = layout.ao[layout.ao_pairs[p].b].views;
                        const auto req = layout.request_3c(p, K, HartreeFock::ERIKernel::Coulomb, 0.0);
                        if (!kern.prepare(req))
                        {
#pragma omp atomic write
                            declined = true;
                            continue;
                        }
                        for (std::size_t ca = 0; ca < A.size(); ++ca)
                            for (std::size_t cb = 0; cb < B.size(); ++cb)
                            {
                                const std::size_t mu = A[ca]->_index, nu = B[cb]->_index;
                                if (A.data() == B.data() && nu > mu)
                                    continue; // diagonal shell pair: μ ≥ ν once
                                const std::size_t hi = std::max(mu, nu), lo = std::min(mu, nu);
                                for (std::size_t cc = 0; cc < C.size(); ++cc)
                                {
                                    kern.deriv2(ca, cb, cc, 0, out);
                                    fn(K, static_cast<Eigen::Index>(hi * (hi + 1) / 2 + lo),
                                       static_cast<Eigen::Index>(aux.offsets[K] + cc), A[ca]->_shell->_atom_index,
                                       B[cb]->_shell->_atom_index, atomC, out);
                                }
                            }
                    }
                }
            }
            if (declined)
                return std::unexpected("RI 3-center second derivative: a shell block exceeds the "
                                       "second-derivative kernel's angular momentum limit.");
            return {};
        }

        // 2c: fn(K, r, c, atomP, atomQ, d), d[6 (3l + p) + 3m + q] =
        // ∂²(P|Q)/∂(leg l, axis p)∂(leg m, axis q), legs P, Q (the kernel's
        // A and C; its B is P's unit partner). Same contract as
        // for_each_2c_deriv.
        template <typename Fn>
        std::expected<void, std::string> for_each_2c_deriv2(
            const HartreeFock::Calculator &calculator, const HartreeFock::Mpi::Stripe &stripe, Fn &&fn)
        {
            if (!calculator._ri_aux_basis)
                return std::unexpected("RI 2-center second derivative: RI auxiliary basis is not loaded.");
            const HartreeFock::AuxBasis &aux = *calculator._ri_aux_basis;
            const std::size_t nshells = aux.shells.size();
            const HartreeFock::Basis no_orbitals{};
            const block::Layout layout(no_orbitals, aux);
            bool declined = false;
#pragma omp parallel
            {
                HartreeFock::Integrals::HgpDeriv2BlockKernel kern;
                std::array<double, 81> out{};
                std::array<double, 36> d{};
#pragma omp for schedule(dynamic)
                for (std::size_t K = 0; K < nshells; ++K)
                {
                    if (!stripe.owns(K))
                        continue;
                    const auto &compP = layout.aux[K];
                    for (std::size_t Lsh = 0; Lsh < nshells; ++Lsh)
                    {
                        const auto &compQ = layout.aux[Lsh];
                        const auto req = layout.request_2c(K, Lsh, HartreeFock::ERIKernel::Coulomb, 0.0);
                        if (!kern.prepare(req))
                        {
#pragma omp atomic write
                            declined = true;
                            continue;
                        }
                        for (std::size_t p = 0; p < compP.size(); ++p)
                            for (std::size_t q = 0; q < compQ.size(); ++q)
                            {
                                kern.deriv2(p, 0, q, 0, out);
                                static constexpr int leg[2] = {0, 2}; // P → A, Q → C
                                for (int l = 0; l < 2; ++l)
                                    for (int a = 0; a < 3; ++a)
                                        for (int m = 0; m < 2; ++m)
                                            for (int b = 0; b < 3; ++b)
                                                d[6 * (3 * l + a) + 3 * m + b] =
                                                    out[9 * (3 * leg[l] + a) + 3 * leg[m] + b];
                                fn(K, static_cast<Eigen::Index>(aux.offsets[K] + p),
                                   static_cast<Eigen::Index>(aux.offsets[Lsh] + q), aux.shells[K]._atom_index,
                                   aux.shells[Lsh]._atom_index, d);
                            }
                    }
                }
            }
            if (declined)
                return std::unexpected("RI 2-center second derivative: a shell block exceeds the "
                                       "second-derivative kernel's angular momentum limit.");
            return {};
        }
    }

    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    compute_3c_eri_deriv(const HartreeFock::Calculator &calculator)
    {
        if (!calculator._ri_aux_basis)
            return std::unexpected("compute_3c_eri_deriv: RI auxiliary basis is not loaded.");
        const std::size_t n_cart = calculator._shells.nbasis();
        std::vector<Eigen::MatrixXd> dJ(
            calculator._molecule.natoms * 3,
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n_cart * (n_cart + 1) / 2),
                                  static_cast<Eigen::Index>(calculator._ri_aux_basis->nfunctions)));
        // Scatter the 9 components to the atoms their legs sit on (atoms may
        // coincide; += accumulates, so translational invariance holds).
        auto ok = for_each_3c_deriv(
            calculator, HartreeFock::Mpi::Stripe{0, 1}, // whole tensor on every rank
            [&](std::size_t, Eigen::Index row, Eigen::Index col, std::size_t atomA,
                std::size_t atomB, std::size_t atomC, const std::array<double, 9> &d)
            {
                for (int q = 0; q < 3; ++q)
                {
                    dJ[atomA * 3 + q](row, col) += d[0 * 3 + q];
                    dJ[atomB * 3 + q](row, col) += d[1 * 3 + q];
                    dJ[atomC * 3 + q](row, col) += d[2 * 3 + q];
                }
            });
        if (!ok)
            return std::unexpected("compute_3c_eri_deriv: " + ok.error());
        return dJ;
    }

    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    compute_3c_eri_deriv_from_ip1(const HartreeFock::Calculator &calculator)
    {
        if (!calculator._ri_aux_basis)
            return std::unexpected("compute_3c_eri_deriv_from_ip1: RI auxiliary basis is not loaded.");
        const auto &aux = *calculator._ri_aux_basis;
        const std::size_t nb = calculator._shells.nbasis();
        std::vector<std::size_t> atom_of(nb);
        for (const auto &v : calculator._shells._basis_functions)
            atom_of[v._index] = v._shell->_atom_index;
        std::vector<Eigen::MatrixXd> dJ(
            calculator._molecule.natoms * 3,
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nb * (nb + 1) / 2),
                                  static_cast<Eigen::Index>(aux.nfunctions)));
        auto ok = for_each_3c_ip1_block(
            calculator, HartreeFock::Mpi::Stripe{0, 1},
            [&](std::size_t K, const std::vector<Eigen::MatrixXd> &ip1)
            {
                const std::size_t atomP = aux.shells[K]._atom_index;
                for (std::size_t cc = 0; 3 * cc < ip1.size(); ++cc)
                {
                    const auto col = static_cast<Eigen::Index>(aux.offsets[K] + cc);
                    for (int q = 0; q < 3; ++q)
                    {
                        const Eigen::MatrixXd &g = ip1[3 * cc + q];
                        for (std::size_t mu = 0; mu < nb; ++mu)
                            for (std::size_t nu = 0; nu <= mu; ++nu)
                            {
                                const auto row = static_cast<Eigen::Index>(mu * (mu + 1) / 2 + nu);
                                const double a = g(mu, nu), b = g(nu, mu);
                                dJ[3 * atom_of[mu] + q](row, col) += a;
                                dJ[3 * atom_of[nu] + q](row, col) += b;
                                dJ[3 * atomP + q](row, col) -= a + b;
                            }
                    }
                }
            });
        if (!ok)
            return std::unexpected("compute_3c_eri_deriv_from_ip1: " + ok.error());
        return dJ;
    }

    std::array<double, 6> compute_2c_deriv_elem(
        const HartreeFock::Shell &shellP, int lPx, int lPy, int lPz,
        const HartreeFock::Shell &shellQ, int lQx, int lQy, int lQz,
        HartreeFock::ERIKernel kernel, double omega)
    {
        std::array<double, 6> result{};

        enum class Weight { None, P, Q };

        // Both P and Q Cartesian norms are fixed at their ORIGINAL momenta — the
        // contracted aux functions' normalizations, not the raised angular parts
        // the derivative recurrence walks (the RG1a.3 normC lesson, on both legs).
        const double normP = cartesian_norm(lPx, lPy, lPz);
        const double normQ = cartesian_norm(lQx, lQy, lQz);

        auto contract = [&](int px, int py, int pz,
                            int qx, int qy, int qz,
                            Weight w) -> double
        {
            double value = 0.0;
            for (Eigen::Index ip = 0; ip < shellP._primitives.size(); ++ip)
            {
                const double wP = (w == Weight::P) ? (2.0 * shellP._primitives(ip)) : 1.0;
                for (Eigen::Index iq = 0; iq < shellQ._primitives.size(); ++iq)
                {
                    const double wQ = (w == Weight::Q) ? (2.0 * shellQ._primitives(iq)) : 1.0;
                    value += wP * wQ *
                             shellP._coefficients(ip) * shellQ._coefficients(iq) *
                             shellP._normalizations(ip) * shellQ._normalizations(iq) *
                             normP * normQ *
                             kernel_primitive(kernel, omega, [&](double w)
                                              { return _2c_eri_primitive(
                                                    shellP._center, shellP._primitives(ip),
                                                    shellQ._center, shellQ._primitives(iq),
                                                    px, py, pz, qx, qy, qz, w); });
                }
            }
            return value;
        };

        for (int a = 0; a < 3; ++a)
        {
            // Centre P: d/dP_a = 2ζ_P·(lP+ê_a) − lPa·(lP−ê_a).
            {
                const int lPa = (a == 0 ? lPx : a == 1 ? lPy : lPz);
                double d = contract(lPx + (a == 0), lPy + (a == 1), lPz + (a == 2),
                                    lQx, lQy, lQz, Weight::P);
                if (lPa > 0)
                    d -= static_cast<double>(lPa) *
                         contract(lPx - (a == 0), lPy - (a == 1), lPz - (a == 2),
                                  lQx, lQy, lQz, Weight::None);
                result[0 * 3 + a] = d;
            }
            // Centre Q: d/dQ_a = 2ζ_Q·(lQ+ê_a) − lQa·(lQ−ê_a).
            {
                const int lQa = (a == 0 ? lQx : a == 1 ? lQy : lQz);
                double d = contract(lPx, lPy, lPz,
                                    lQx + (a == 0), lQy + (a == 1), lQz + (a == 2), Weight::Q);
                if (lQa > 0)
                    d -= static_cast<double>(lQa) *
                         contract(lPx, lPy, lPz,
                                  lQx - (a == 0), lQy - (a == 1), lQz - (a == 2), Weight::None);
                result[1 * 3 + a] = d;
            }
        }

        return result;
    }

    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    compute_2c_eri_deriv(const HartreeFock::Calculator &calculator)
    {
        if (!calculator._ri_aux_basis)
            return std::unexpected("compute_2c_eri_deriv: RI auxiliary basis is not loaded.");
        const auto naux = static_cast<Eigen::Index>(calculator._ri_aux_basis->nfunctions);
        std::vector<Eigen::MatrixXd> dV(calculator._molecule.natoms * 3,
                                        Eigen::MatrixXd::Zero(naux, naux));
        auto ok = for_each_2c_deriv(
            calculator, HartreeFock::Mpi::Stripe{0, 1}, // whole tensor on every rank
            [&](std::size_t, Eigen::Index r, Eigen::Index c, std::size_t atomP,
                std::size_t atomQ, const std::array<double, 6> &d)
            {
                for (int a = 0; a < 3; ++a)
                {
                    dV[atomP * 3 + a](r, c) += d[0 * 3 + a];
                    dV[atomQ * 3 + a](r, c) += d[1 * 3 + a];
                }
            });
        if (!ok)
            return std::unexpected("compute_2c_eri_deriv: " + ok.error());
        return dV;
    }

    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    compute_3c_eri_deriv2(const HartreeFock::Calculator &calculator)
    {
        if (!calculator._ri_aux_basis)
            return std::unexpected("compute_3c_eri_deriv2: RI auxiliary basis is not loaded.");
        const std::size_t n_cart = calculator._shells.nbasis();
        const std::size_t ncoord = calculator._molecule.natoms * 3;
        std::vector<Eigen::MatrixXd> d2J(
            ncoord * ncoord,
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n_cart * (n_cart + 1) / 2),
                                  static_cast<Eigen::Index>(calculator._ri_aux_basis->nfunctions)));
        auto ok = for_each_3c_deriv2(
            calculator, HartreeFock::Mpi::Stripe{0, 1}, // whole tensor on every rank
            [&](std::size_t, Eigen::Index row, Eigen::Index col, std::size_t atomA, std::size_t atomB,
                std::size_t atomC, const std::array<double, 81> &d)
            {
                const std::size_t atom[3] = {atomA, atomB, atomC};
                for (int s = 0; s < 3; ++s)
                    for (int p = 0; p < 3; ++p)
                        for (int t = 0; t < 3; ++t)
                            for (int q = 0; q < 3; ++q)
                                d2J[(3 * atom[s] + p) * ncoord + 3 * atom[t] + q](row, col) +=
                                    d[9 * (3 * s + p) + 3 * t + q];
            });
        if (!ok)
            return std::unexpected("compute_3c_eri_deriv2: " + ok.error());
        return d2J;
    }

    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    compute_2c_eri_deriv2(const HartreeFock::Calculator &calculator)
    {
        if (!calculator._ri_aux_basis)
            return std::unexpected("compute_2c_eri_deriv2: RI auxiliary basis is not loaded.");
        const auto naux = static_cast<Eigen::Index>(calculator._ri_aux_basis->nfunctions);
        const std::size_t ncoord = calculator._molecule.natoms * 3;
        std::vector<Eigen::MatrixXd> d2V(ncoord * ncoord, Eigen::MatrixXd::Zero(naux, naux));
        auto ok = for_each_2c_deriv2(
            calculator, HartreeFock::Mpi::Stripe{0, 1},
            [&](std::size_t, Eigen::Index r, Eigen::Index c, std::size_t atomP, std::size_t atomQ,
                const std::array<double, 36> &d)
            {
                const std::size_t atom[2] = {atomP, atomQ};
                for (int l = 0; l < 2; ++l)
                    for (int a = 0; a < 3; ++a)
                        for (int m = 0; m < 2; ++m)
                            for (int b = 0; b < 3; ++b)
                                d2V[(3 * atom[l] + a) * ncoord + 3 * atom[m] + b](r, c) +=
                                    d[6 * (3 * l + a) + 3 * m + b];
            });
        if (!ok)
            return std::unexpected("compute_2c_eri_deriv2: " + ok.error());
        return d2V;
    }

    Eigen::MatrixXd build_ri_gamma3_ov(
        const Eigen::MatrixXd &D_ovov,
        const Eigen::MatrixXd &b_ov)
    {
        // Γ3_{(ia),Q} = Σ_{jb} D_{(ia),(jb)} B_{(jb),Q}. Both index the ov space
        // as i*nvirt+a; b_ov rows are that same packing (build_ri_mo_block with
        // C_occ, C_virt). Plain matrix product.
        return D_ovov * b_ov;
    }

    namespace
    {
        // The contraction densities of the RI 2e derivative, lifted to the
        // Cartesian legs the derivative loops run on: wg (packed Cartesian
        // pair × Cartesian aux, bra weight folded in) pairs with d(μν|P), and
        // γ_PQ (Cartesian aux²) with −½ d(P|Q). Shared by the gradient (first
        // derivatives) and the Hessian's frozen-fit term (second derivatives),
        // so both contract the identical density.
        struct RIContraction
        {
            Eigen::MatrixXd wg, gamma_pq;
        };

        std::expected<RIContraction, std::string> lift_ri_contraction(
            const HartreeFock::Calculator &calculator, const Eigen::MatrixXd &gamma3, const Eigen::MatrixXd &x_proj,
            bool bra_prefolded)
        {
            // gamma3 and x_proj live in the working (fitted) space: working AO
            // pairs × fitted aux functions, spherical when the run is. The
            // derivative loops are Cartesian on both legs, so wg and γ_PQ are
            // lifted to Cartesian below (docs/RI_JK_ROUTINE.md step 16).
            const std::size_t nb = calculator.working_nbasis();
            const auto npair = static_cast<Eigen::Index>(nb * (nb + 1) / 2);
            if (!calculator._ri_aux_basis)
                return std::unexpected("RI auxiliary basis is not loaded.");
            if (gamma3.rows() != npair || x_proj.rows() != npair || gamma3.cols() != x_proj.cols())
                return std::unexpected("gamma3/x_proj shape does not match the working AO pair count.");

            // Bra pair weight. When gamma3's bra is a SINGLE ordering (μ≥ν only, e.g.
            // a bra-symmetric density), off-diagonal packed pairs stand in for both
            // (μν) and (νμ), so w=(μ==ν?1:2) recovers the full bra sum (build_ri_j
            // convention). When gamma3 is already the sum of both orderings
            // (bra_prefolded — the general non-bra-symmetric dm2buf case), w=1.
            Eigen::VectorXd w(npair);
            {
                Eigen::Index row = 0;
                for (std::size_t mu = 0; mu < nb; ++mu)
                    for (std::size_t nu = 0; nu <= mu; ++nu, ++row)
                        w(row) = (bra_prefolded || mu == nu) ? 1.0 : 2.0;
            }

            // Both terms couple through V^{-1}, not V^{-1/2}: the fitted ERI is
            // (μν|λσ) = J V^{-1} Jᵀ, so d(μν|λσ) pairs dJ with (V^{-1}Jᵀ) and dV with
            // (J V^{-1})…(V^{-1}Jᵀ). gamma3 = Σ_{λσ} Γ·X (X = J V^{-1}) carries one
            // V^{-1}; x_proj is the raw X factors (the other leg of the metric fold).
            Eigen::MatrixXd wg = w.asDiagonal() * gamma3; // w · Σ Γ·X, bra fold

            // Metric-derivative charge γ_{PQ} = Σ_{(μν)} w·x_{(μν),P}·gamma3_{(μν),Q}.
            Eigen::MatrixXd gamma_pq = (w.asDiagonal() * x_proj).transpose() * gamma3;

            // Spherical orbital basis: Σ_{μν} G_Q(μν) d(μν|Q) with d_sph = C d_cart Cᵀ
            // equals Σ_{ab} (Cᵀ G_Q C)(ab) d_cart(ab|Q). Unpack each column to the
            // symmetric full G_Q (the packed sum w·gamma3 over μ≥ν, halved off the
            // diagonal), lift it, and repack with the Cartesian pair weight.
            if (calculator._shells._spherical)
            {
                auto lifted = transform_packed_pairs(wg, calculator._shells, true, 0.5, 2.0);
                if (!lifted)
                    return std::unexpected(lifted.error());
                wg = std::move(*lifted);
            }
            // Spherical aux: d(·|P)_sph = Σ_c T_Pc d(·|c)_cart, dV_sph = T dV_cart Tᵀ,
            // so wg → wg T and γ → Tᵀ γ T = ((γ T)ᵀ T)ᵀ, by aux shell block.
            const HartreeFock::AuxBasis &aux_basis = *calculator._ri_aux_basis;
            wg = transform_aux_columns(wg, aux_basis, true);
            gamma_pq = transform_aux_columns(Eigen::MatrixXd(transform_aux_columns(gamma_pq, aux_basis, true).transpose()),
                                             aux_basis, true)
                           .transpose();
            return RIContraction{std::move(wg), std::move(gamma_pq)};
        }
    } // namespace

    std::expected<Eigen::MatrixXd, std::string> build_ri_two_electron_gradient(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &gamma3,
        const Eigen::MatrixXd &x_proj,
        bool bra_prefolded,
        HartreeFock::ERIKernel kernel,
        double omega)
    {
        auto lifted = lift_ri_contraction(calculator, gamma3, x_proj, bra_prefolded);
        if (!lifted)
            return std::unexpected("build_ri_two_electron_gradient: " + lifted.error());
        const Eigen::MatrixXd &wg = lifted->wg, &gamma_pq = lifted->gamma_pq;
        const std::size_t natoms = calculator._molecule.natoms;

        // Streamed: each derivative element is contracted the moment it is
        // computed, so the 3·natoms × npair × naux derivative tensor is never
        // stored (docs/RI_JK_ROUTINE.md step 7). The loops run threaded
        // over aux shells; each shell accumulates into its own natoms × 3
        // partial, summed in shell order, so the gradient is the same at any
        // thread count (G6, docs/GRADIENT_INTEGRAL_PERFORMANCE.md).
        const std::size_t nshells = calculator._ri_aux_basis->shells.size();
        std::vector<Eigen::MatrixXd> part3(
            nshells, Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(natoms), 3));
        std::vector<Eigen::MatrixXd> part2 = part3;

        // 3-center: Σ_{(μν),Q} w·gamma3·dJ, each leg on its own atom.
        // Each rank visits its own aux shells; two_e is summed over ranks below.
        const HartreeFock::Mpi::Stripe stripe;
        auto ok3 = for_each_3c_deriv(
            calculator, stripe,
            [&](std::size_t K, Eigen::Index row, Eigen::Index col, std::size_t atomA,
                std::size_t atomB, std::size_t atomC, const std::array<double, 9> &d)
            {
                Eigen::MatrixXd &out = part3[K];
                const double g = wg(row, col);
                for (int q = 0; q < 3; ++q)
                {
                    out(static_cast<Eigen::Index>(atomA), q) += g * d[0 * 3 + q];
                    out(static_cast<Eigen::Index>(atomB), q) += g * d[1 * 3 + q];
                    out(static_cast<Eigen::Index>(atomC), q) += g * d[2 * 3 + q];
                }
            },
            kernel, omega);
        if (!ok3)
            return std::unexpected(ok3.error());

        // 2-center metric correction: −½ Σ_{PQ} γ_{PQ}·dV. The ½ is real — it
        // balances the metric leg against the (unfactored) 3-center leg,
        // matching the dense two_e term to fitting accuracy (gated RG2.2).
        auto ok2 = for_each_2c_deriv(
            calculator, stripe,
            [&](std::size_t K, Eigen::Index r, Eigen::Index c, std::size_t atomP,
                std::size_t atomQ, const std::array<double, 6> &d)
            {
                Eigen::MatrixXd &out = part2[K];
                const double g = -0.5 * gamma_pq(r, c);
                for (int a = 0; a < 3; ++a)
                {
                    out(static_cast<Eigen::Index>(atomP), a) += g * d[0 * 3 + a];
                    out(static_cast<Eigen::Index>(atomQ), a) += g * d[1 * 3 + a];
                }
            },
            kernel, omega);
        if (!ok2)
            return std::unexpected(ok2.error());

        Eigen::MatrixXd two_e = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(natoms), 3);
        for (const auto &p3 : part3)
            two_e += p3;
        for (const auto &p2 : part2)
            two_e += p2;
        sum_over_ranks(two_e);
        return two_e;
    }

    namespace
    {
        // X = J V^{-1} in packed (μ≥ν) pair × aux form, from the fitted pair
        // factors B = J V^{-1/2} and the metric they were fitted in: one more
        // V^{-1/2}, applied the way fit_pair_factors applies the first.
        Eigen::MatrixXd x_pair_factors(const Eigen::MatrixXd &B, const MetricFactorization &metric)
        {
            // Pruned transform T with V^{-1} = Tᵀ T on the kept modes, B = J Tᵀ;
            // Cholesky V = L Lᵀ, B = J L^{-T}, X = B L^{-1} (apply_metric_to_rows).
            return apply_metric_to_rows(B, metric, true); // packed pair × aux
        }

        Eigen::MatrixXd build_ri_x_pair_factors(const HartreeFock::Calculator &calculator)
        {
            return x_pair_factors(calculator._ri_pair_factors, *calculator._ri_metric_factor);
        }
    }

    namespace
    {
        // The shared core of the two pair-block contractions. For every aux
        // function Q and a symmetric factor F[Q] (nao × nao, from factor(Q, F)),
        //   W[Q](p,q) = Σ_{rs} dm2[p,q,r,s] F[Q](r,s)
        //             = Σ_blocks weight (M + M^T),  M = L_o G_Q L_v^T,
        //   G_Q(i,a)  = Σ_{jb} t[(ia),(jb)] (R_o^T F[Q] R_v)(j,b),
        // and sink(Q, W) receives it. Two passes over Q (the ket factors, one
        // GEMM per block, then W), each threaded over Q with Q-owned writes;
        // sink runs concurrently for different Q and must write only Q-owned
        // storage. Memory: (n_j·n_b + n_i·n_a) · naux per block. Under MPI only
        // this rank's Q (Mpi::Stripe) reach factor and sink; the caller sums
        // its result over ranks.
        template <typename Factor, typename Sink>
        void for_each_pair_block_w(const std::vector<PairDensityBlock> &blocks,
                                   Eigen::Index nao, Eigen::Index naux,
                                   Factor &&factor, Sink &&sink)
        {
            using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
            const HartreeFock::Mpi::Stripe stripe;
            // Per block, the factor projected onto the ket (j, b) and, for a
            // symmetrized block, onto the bra (i, a).
            std::vector<Eigen::MatrixXd> ket(blocks.size()), bra(blocks.size());
            for (std::size_t k = 0; k < blocks.size(); ++k)
            {
                ket[k].setZero(blocks[k].ket_occ.cols() * blocks[k].ket_virt.cols(), naux);
                if (blocks[k].symmetrize)
                    bra[k].setZero(blocks[k].bra_occ.cols() * blocks[k].bra_virt.cols(), naux);
            }
#pragma omp parallel for schedule(dynamic)
            for (Eigen::Index Q = 0; Q < naux; ++Q)
            {
                if (!stripe.owns(static_cast<std::size_t>(Q)))
                    continue;
                Eigen::MatrixXd F(nao, nao);
                factor(Q, F);
                for (std::size_t k = 0; k < blocks.size(); ++k)
                {
                    const RowMat f = blocks[k].ket_occ.transpose() * F * blocks[k].ket_virt; // (j, b)
                    ket[k].col(Q) = Eigen::Map<const Eigen::VectorXd>(f.data(), f.size());
                    if (blocks[k].symmetrize)
                    {
                        const RowMat e = blocks[k].bra_occ.transpose() * F * blocks[k].bra_virt; // (i, a)
                        bra[k].col(Q) = Eigen::Map<const Eigen::VectorXd>(e.data(), e.size());
                    }
                }
            }
            // G = t ket ((ia) x Q) and, symmetrized, H = t^T bra ((jb) x Q).
            std::vector<Eigen::MatrixXd> G(blocks.size()), H(blocks.size());
            for (std::size_t k = 0; k < blocks.size(); ++k)
            {
                const auto &b = blocks[k];
                if (!b.fill)
                {
                    G[k] = b.t * ket[k];
                    if (b.symmetrize)
                        H[k] = b.t.transpose() * bra[k];
                    continue;
                }
                // t streamed by occupied tile: one (n_i_tile n_a) x (n_j n_b)
                // slab of at most ~64 MB at a time.
                const Eigen::Index ni = b.bra_occ.cols(), na = b.bra_virt.cols();
                const Eigen::Index njb = b.ket_occ.cols() * b.ket_virt.cols();
                G[k].resize(ni * na, naux);
                if (b.symmetrize)
                    H[k].setZero(njb, naux);
                const Eigen::Index row_bytes = std::max<Eigen::Index>(1, na * njb) * 8;
                const Eigen::Index tile = std::clamp<Eigen::Index>((Eigen::Index{64} << 20) / row_bytes, 1, std::max<Eigen::Index>(ni, 1));
                std::vector<double> slab;
                for (Eigen::Index i0 = 0; i0 < ni; i0 += tile)
                {
                    const Eigen::Index nt = std::min(tile, ni - i0);
                    slab.assign(static_cast<std::size_t>(nt * na * njb), 0.0);
                    b.fill(static_cast<int>(i0), static_cast<int>(nt), slab.data());
                    const Eigen::Map<const RowMat> t_tile(slab.data(), nt * na, njb);
                    G[k].middleRows(i0 * na, nt * na).noalias() = t_tile * ket[k];
                    if (b.symmetrize)
                        H[k].noalias() += t_tile.transpose() * bra[k].middleRows(i0 * na, nt * na);
                }
            }
            ket.clear();
            bra.clear();
#pragma omp parallel for schedule(dynamic)
            for (Eigen::Index Q = 0; Q < naux; ++Q)
            {
                if (!stripe.owns(static_cast<std::size_t>(Q)))
                    continue;
                Eigen::MatrixXd W = Eigen::MatrixXd::Zero(nao, nao);
                for (std::size_t k = 0; k < blocks.size(); ++k)
                {
                    const auto &b = blocks[k];
                    const Eigen::Map<const RowMat> GQ(G[k].col(Q).data(), b.bra_occ.cols(), b.bra_virt.cols());
                    const Eigen::MatrixXd M = b.bra_occ * GQ * b.bra_virt.transpose();
                    if (!b.symmetrize)
                    {
                        W += b.weight * (M + M.transpose());
                        continue;
                    }
                    // The bra <-> ket image: its bra is this block's ket.
                    const Eigen::Map<const RowMat> HQ(H[k].col(Q).data(), b.ket_occ.cols(), b.ket_virt.cols());
                    const Eigen::MatrixXd N = b.ket_occ * HQ * b.ket_virt.transpose();
                    W += 0.5 * b.weight * (M + M.transpose() + N + N.transpose());
                }
                sink(Q, W);
            }
        }
    }

    std::pair<Eigen::MatrixXd, Eigen::MatrixXd> build_ri_gamma3_from_pair_blocks(
        const HartreeFock::Calculator &calculator,
        const std::vector<PairDensityBlock> &blocks)
    {
        const Eigen::MatrixXd x_pair = build_ri_x_pair_factors(calculator);
        const Eigen::Index naux = x_pair.cols();
        const auto n = static_cast<Eigen::Index>(calculator.working_nbasis());
        Eigen::MatrixXd gamma3 = Eigen::MatrixXd::Zero(n * (n + 1) / 2, naux);
        for_each_pair_block_w(
            blocks, n, naux,
            [&](Eigen::Index Q, Eigen::MatrixXd &F)
            {
                for (Eigen::Index mu = 0, pr = 0; mu < n; ++mu)
                    for (Eigen::Index nu = 0; nu <= mu; ++nu, ++pr)
                        F(mu, nu) = F(nu, mu) = x_pair(pr, Q);
            },
            [&](Eigen::Index Q, const Eigen::MatrixXd &W)
            {
                // Packed bra folds μ<ν into μ≥ν: dm2[μν] + dm2[νμ].
                for (Eigen::Index mu = 0, pr = 0; mu < n; ++mu)
                    for (Eigen::Index nu = 0; nu <= mu; ++nu, ++pr)
                        gamma3(pr, Q) = (mu == nu) ? W(mu, nu) : W(mu, nu) + W(nu, mu);
            });
        sum_over_ranks(gamma3);
        return {gamma3, x_pair};
    }

    namespace
    {
        // Column Q of a packed (μ ≥ ν) pair × aux matrix as a symmetric matrix.
        void unpack_pair_column(const Eigen::MatrixXd &X, Eigen::Index Q, Eigen::MatrixXd &XQ)
        {
            for (Eigen::Index mu = 0, r = 0; mu < XQ.rows(); ++mu)
                for (Eigen::Index nu = 0; nu <= mu; ++nu, ++r)
                    XQ(mu, nu) = XQ(nu, mu) = X(r, Q);
        }

        // c_Q = Σ_λσ P_λσ X_{λσ,Q} over all λσ, for a symmetric P.
        Eigen::RowVectorXd project_on_fit(const Eigen::MatrixXd &P, const Eigen::MatrixXd &X)
        {
            Eigen::VectorXd packed(X.rows());
            for (Eigen::Index mu = 0, r = 0; mu < P.rows(); ++mu)
                for (Eigen::Index nu = 0; nu <= mu; ++nu, ++r)
                    packed(r) = (mu == nu ? 1.0 : 2.0) * P(mu, nu);
            return packed.transpose() * X;
        }

        // The SCF three-index density of one fit (X = J V⁻¹ packed, working
        // basis). build_ri_two_electron_gradient returns ½ Σ G d(μν|λσ)_fit
        // for the three-index density of G; the SCF term is ¼ Σ Γ d, so
        // G = Γ/2:
        //   G = Pt⊗Pt [Coulomb fit only] − k (Pa·Pa + Pb·Pb)
        //   gamma3_{μν,Q} = Σ_λσ G_{μν,λσ} X_{λσ,Q}
        //                 = Pt_μν c_Q − k (Pa X[Q] Pa + Pb X[Q] Pb)_μν,
        //   c_Q = Σ_λσ Pt_λσ X_{λσ,Q}  (full λσ sum: packed with weight 2).
        // Shared by the RI-JK gradient and the Hessian's frozen-fit term.
        Eigen::MatrixXd build_scf_gamma3(const Eigen::MatrixXd &Pa, const Eigen::MatrixXd &Pb,
                                         const Eigen::MatrixXd &X, double k, bool coulomb)
        {
            const Eigen::Index n = Pa.rows();
            const Eigen::Index npair = n * (n + 1) / 2;
            const Eigen::MatrixXd Pt = Pa + Pb;
            const bool same_spin = (&Pa == &Pb) || (Pa.array() == Pb.array()).all();

            // Pσ X[Q] Pσ through Pσ = U s Uᵀ (symmetric_low_rank): U s (Uᵀ X[Q] U) s Uᵀ
            // costs 2 nb²·rank per aux function instead of 2 nb³
            // (docs/RI_KERNEL_PERFORMANCE.md K4); a full-rank or non-symmetric
            // density keeps the dense product.
            struct Factored
            {
                Eigen::MatrixXd U;
                Eigen::VectorXd s;
                bool low = false;
            };
            const auto factor = [&](const Eigen::MatrixXd &P)
            {
                Factored f;
                f.low = symmetric_low_rank(P, f.U, f.s) && f.U.cols() < n;
                return f;
            };
            const Factored fa = factor(Pa), fb = same_spin ? Factored{} : factor(Pb);
            const auto sandwich = [](const Eigen::MatrixXd &P, const Factored &f, const Eigen::MatrixXd &XQ)
            {
                if (!f.low)
                    return Eigen::MatrixXd(P * XQ * P);
                const Eigen::MatrixXd M = f.s.asDiagonal() * (f.U.transpose() * (XQ * f.U)) * f.s.asDiagonal();
                return Eigen::MatrixXd((f.U * M) * f.U.transpose());
            };

            const Eigen::Index naux = X.cols();
            Eigen::RowVectorXd c = Eigen::RowVectorXd::Zero(naux);
            if (coulomb)
                c = project_on_fit(Pt, X);

            const HartreeFock::Mpi::Stripe stripe;
            Eigen::MatrixXd gamma3 = Eigen::MatrixXd::Zero(npair, naux);
#pragma omp parallel for schedule(dynamic)
            for (Eigen::Index Q = 0; Q < naux; ++Q)
            {
                if (!stripe.owns(static_cast<std::size_t>(Q)))
                    continue;
                Eigen::MatrixXd XQ(n, n);
                unpack_pair_column(X, Q, XQ);
                Eigen::MatrixXd K = Eigen::MatrixXd::Zero(n, n);
                if (k != 0.0)
                    K = same_spin ? Eigen::MatrixXd(2.0 * sandwich(Pa, fa, XQ))
                                  : Eigen::MatrixXd(sandwich(Pa, fa, XQ) + sandwich(Pb, fb, XQ));
                for (Eigen::Index mu = 0, r = 0; mu < n; ++mu)
                    for (Eigen::Index nu = 0; nu <= mu; ++nu, ++r)
                        gamma3(r, Q) = Pt(mu, nu) * c(Q) - k * K(mu, nu);
            }
            sum_over_ranks(gamma3);
            return gamma3;
        }
    } // namespace

    std::expected<Eigen::MatrixXd, std::string> build_ri_scf_two_electron_gradient(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &Pa,
        const Eigen::MatrixXd &Pb,
        const std::vector<RIExchangeTerm> &exchange)
    {
        // Working-basis densities: the fitted factors X are in the working
        // basis, and build_ri_two_electron_gradient lifts to Cartesian.
        const auto n = static_cast<Eigen::Index>(calculator.working_nbasis());
        const Eigen::Index npair = n * (n + 1) / 2;
        if (!calculator._ri_metric_factor || calculator._ri_pair_factors.rows() != npair)
            return std::unexpected("RI-JK gradient: the RI cache is not ready for this basis.");
        if (Pa.rows() != n || Pa.cols() != n || Pb.rows() != n || Pb.cols() != n)
            return std::unexpected("RI-JK gradient: density size does not match the AO basis.");

        // Per fit (Coulomb, then each attenuated exchange kernel) with its own X.
        const auto fit_gradient = [&](const Eigen::MatrixXd &X, double k, bool coulomb,
                                      HartreeFock::ERIKernel kernel, double omega)
        {
            return build_ri_two_electron_gradient(calculator, build_scf_gamma3(Pa, Pb, X, k, coulomb), X, false,
                                                  kernel, omega);
        };

        double k_coulomb = 0.0;
        for (const auto &t : exchange)
            if (t.kernel == HartreeFock::ERIKernel::Coulomb)
                k_coulomb += t.coefficient;
        auto two_e = fit_gradient(build_ri_x_pair_factors(calculator), k_coulomb, true,
                                  HartreeFock::ERIKernel::Coulomb, 0.0);
        if (!two_e)
            return two_e;
        for (const auto &t : exchange)
        {
            if (t.kernel == HartreeFock::ERIKernel::Coulomb)
                continue;
            const RIFit fit = find_ri_fit(calculator, t.kernel, t.omega);
            if (!fit.factors || !fit.metric)
                return std::unexpected("RI-JK gradient: the attenuated RI fit is not ready at this geometry.");
            auto part = fit_gradient(x_pair_factors(*fit.factors, *fit.metric), t.coefficient, false,
                                     t.kernel, t.omega);
            if (!part)
                return part;
            *two_e += *part;
        }
        return two_e;
    }

    std::expected<Eigen::MatrixXd, std::string> build_ri_bilinear_two_electron_gradient(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &coulomb_d,
        const Eigen::MatrixXd &coulomb_p,
        const std::vector<RIBilinearExchange> &exchange)
    {
        const auto n = static_cast<Eigen::Index>(calculator.working_nbasis());
        const Eigen::Index npair = n * (n + 1) / 2;
        if (!calculator._ri_metric_factor || calculator._ri_pair_factors.rows() != npair)
            return std::unexpected("RI bilinear gradient: the RI cache is not ready for this basis.");
        const auto square = [n](const Eigen::MatrixXd &m) { return m.rows() == n && m.cols() == n; };
        bool sized = square(coulomb_d) && square(coulomb_p);
        for (const auto &x : exchange)
            sized = sized && square(x.d) && square(x.p);
        if (!sized)
            return std::unexpected("RI bilinear gradient: density size does not match the AO basis.");

        // build_ri_two_electron_gradient returns ½ Σ G d, and G must be symmetric
        // under μ<->ν and bra<->ket, so G is twice the symmetrized density:
        //   gamma3_{μν,Q} = D_μν c^P_Q + P_μν c^D_Q + Σ_x f_x (D X[Q] P + P X[Q] D)_μν.
        // With P = U s Uᵀ of rank o (an SCF density), D X[Q] P = (D X[Q] U s) Uᵀ
        // costs nb²·o.
        const Eigen::MatrixXd X = build_ri_x_pair_factors(calculator);
        const Eigen::RowVectorXd cd = project_on_fit(coulomb_d, X), cp = project_on_fit(coulomb_p, X);
        struct Factored
        {
            Eigen::MatrixXd Us, Ut; // P = Us Ut
        };
        std::vector<Factored> p_factors;
        for (const auto &x : exchange)
        {
            Eigen::MatrixXd U;
            Eigen::VectorXd s;
            if (symmetric_low_rank(x.p, U, s) && U.cols() < n)
                p_factors.push_back({U * s.asDiagonal(), U.transpose()});
            else
                p_factors.push_back({x.p, Eigen::MatrixXd::Identity(n, n)});
        }

        const HartreeFock::Mpi::Stripe stripe;
        Eigen::MatrixXd gamma3 = Eigen::MatrixXd::Zero(npair, X.cols());
#pragma omp parallel for schedule(dynamic)
        for (Eigen::Index Q = 0; Q < X.cols(); ++Q)
        {
            if (!stripe.owns(static_cast<std::size_t>(Q)))
                continue;
            Eigen::MatrixXd XQ(n, n);
            unpack_pair_column(X, Q, XQ);
            Eigen::MatrixXd K = Eigen::MatrixXd::Zero(n, n);
            for (std::size_t k = 0; k < exchange.size(); ++k)
                K += exchange[k].factor * ((exchange[k].d * (XQ * p_factors[k].Us)) * p_factors[k].Ut);
            for (Eigen::Index mu = 0, r = 0; mu < n; ++mu)
                for (Eigen::Index nu = 0; nu <= mu; ++nu, ++r)
                    gamma3(r, Q) = coulomb_d(mu, nu) * cp(Q) + coulomb_p(mu, nu) * cd(Q) + K(mu, nu) + K(nu, mu);
        }
        sum_over_ranks(gamma3);
        return build_ri_two_electron_gradient(calculator, gamma3, X);
    }

    namespace
    {
        // D^q(P, Q) = ∂/∂P_q (P|Q) on Cartesian aux, whole on every rank. The
        // metric derivative is V^x_PQ = [P on a] D^q(P,Q) + [Q on a] D^q(Q,P)
        // for x = (a, q): 3 naux² instead of 3N full dV matrices.
        std::expected<std::array<Eigen::MatrixXd, 3>, std::string> metric_leg_derivative(
            const HartreeFock::Calculator &calculator)
        {
            const auto naux = static_cast<Eigen::Index>(calculator._ri_aux_basis->nfunctions);
            std::array<Eigen::MatrixXd, 3> D;
            D.fill(Eigen::MatrixXd::Zero(naux, naux));
            auto ok = for_each_2c_deriv(calculator, HartreeFock::Mpi::Stripe{},
                                        [&](std::size_t, Eigen::Index row, Eigen::Index col, std::size_t,
                                            std::size_t, const std::array<double, 6> &d)
                                        {
                                            for (int q = 0; q < 3; ++q)
                                                D[q](row, col) = d[q];
                                        });
            if (!ok)
                return std::unexpected(ok.error());
            for (auto &Dq : D)
                sum_over_ranks(Dq);
            return D;
        }
    }

    std::expected<Eigen::MatrixXd, std::string> build_ri_scf_two_electron_hessian(
        const HartreeFock::Calculator &calculator, const Eigen::MatrixXd &P)
    {
        const auto n = static_cast<Eigen::Index>(calculator.working_nbasis());
        if (!calculator._ri_aux_basis || !calculator._ri_metric_factor ||
            calculator._ri_pair_factors.rows() != n * (n + 1) / 2)
            return std::unexpected("RI-JK Hessian: the RI cache is not ready for this basis.");
        if (P.rows() != n || P.cols() != n)
            return std::unexpected("RI-JK Hessian: density size does not match the AO basis.");
        const auto &aux = *calculator._ri_aux_basis;
        const std::size_t natoms = calculator._molecule.natoms;
        const auto ncoord = static_cast<Eigen::Index>(3 * natoms);
        const Eigen::MatrixXd X = build_ri_x_pair_factors(calculator);
        const HartreeFock::Mpi::Stripe stripe;

        // ── Frozen-fit term: the gradient's contraction (same Γ, same lift)
        // against second-derivative integrals.
        const Eigen::MatrixXd half = 0.5 * P;
        auto lifted = lift_ri_contraction(calculator, build_scf_gamma3(half, half, X, 1.0, true), X, false);
        if (!lifted)
            return std::unexpected("RI-JK Hessian: " + lifted.error());
        const Eigen::MatrixXd &wg = lifted->wg, &gamma_pq = lifted->gamma_pq;
        std::vector<Eigen::MatrixXd> part(aux.shells.size(), Eigen::MatrixXd::Zero(ncoord, ncoord));
        auto ok3 = for_each_3c_deriv2(
            calculator, stripe,
            [&](std::size_t K, Eigen::Index row, Eigen::Index col, std::size_t atomA, std::size_t atomB,
                std::size_t atomC, const std::array<double, 81> &d)
            {
                const double g = wg(row, col);
                const std::size_t atom[3] = {atomA, atomB, atomC};
                for (int s = 0; s < 3; ++s)
                    for (int p = 0; p < 3; ++p)
                        for (int t = 0; t < 3; ++t)
                            for (int q = 0; q < 3; ++q)
                                part[K](3 * atom[s] + p, 3 * atom[t] + q) += g * d[9 * (3 * s + p) + 3 * t + q];
            });
        if (!ok3)
            return std::unexpected("RI-JK Hessian: " + ok3.error());
        auto ok2 = for_each_2c_deriv2(
            calculator, stripe,
            [&](std::size_t K, Eigen::Index r, Eigen::Index c, std::size_t atomP, std::size_t atomQ,
                const std::array<double, 36> &d)
            {
                const double g = -0.5 * gamma_pq(r, c);
                const std::size_t atom[2] = {atomP, atomQ};
                for (int l = 0; l < 2; ++l)
                    for (int a = 0; a < 3; ++a)
                        for (int m = 0; m < 2; ++m)
                            for (int b = 0; b < 3; ++b)
                                part[K](3 * atom[l] + a, 3 * atom[m] + b) += g * d[6 * (3 * l + a) + 3 * m + b];
            });
        if (!ok2)
            return std::unexpected("RI-JK Hessian: " + ok2.error());
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(ncoord, ncoord);
        for (const auto &p : part)
            H += p;
        part.clear();
        sum_over_ranks(H);

        // ── Fit-response term Σ_t w_t r_tᵀ V⁻¹ r_t (docs/RI_JK_HESSIAN.md, "The math").
        // P = U s Uᵀ in the working basis; the exchange terms are the pairs
        // d_kl = u_k u_lᵀ with w_kl = −½ s_k s_l (s = 2 for RHF gives −2), the
        // Coulomb term is d = P = Σ_k s_k d_kk with w = 1. Integrals are
        // Cartesian on every leg: u lifts as Cᵀ u, and r is built on the
        // Cartesian aux and taken to the fitted space as r Tᵀ.
        Eigen::MatrixXd Uw;
        Eigen::VectorXd s;
        if (!symmetric_low_rank(P, Uw, s))
            return std::unexpected("RI-JK Hessian: the density is not symmetric.");
        const Eigen::Index r = Uw.cols();
        const Eigen::MatrixXd U = calculator._shells._spherical
                                      ? Eigen::MatrixXd(calculator._shells._cart_to_sph.transpose() * Uw)
                                      : Uw;
        const auto nb = static_cast<Eigen::Index>(calculator._shells.nbasis());
        const auto naux = static_cast<Eigen::Index>(aux.nfunctions);
        const Eigen::Index nfit = X.cols();

        std::vector<std::size_t> ao_atom(static_cast<std::size_t>(nb));
        for (const auto &v : calculator._shells._basis_functions)
            ao_atom[v._index] = v._shell->_atom_index;
        std::vector<std::size_t> aux_atom(static_cast<std::size_t>(naux));
        std::vector<std::vector<Eigen::Index>> aux_on(natoms);
        for (std::size_t K = 0; K < aux.shells.size(); ++K)
        {
            const std::size_t end = K + 1 < aux.shells.size() ? aux.offsets[K + 1] : aux.nfunctions;
            for (std::size_t P = aux.offsets[K]; P < end; ++P)
            {
                aux_atom[P] = aux.shells[K]._atom_index;
                aux_on[aux_atom[P]].push_back(static_cast<Eigen::Index>(P));
            }
        }

        // Fitted charges c_kl,Q = u_kᵀ X[Q] u_l (working basis, row k r + l),
        // lifted to the Cartesian aux: c̃ = c T.
        Eigen::MatrixXd cfit(r * r, nfit);
#pragma omp parallel for schedule(dynamic)
        for (Eigen::Index Q = 0; Q < nfit; ++Q)
        {
            Eigen::MatrixXd XQ(n, n);
            for (Eigen::Index mu = 0, row = 0; mu < n; ++mu)
                for (Eigen::Index nu = 0; nu <= mu; ++nu, ++row)
                    XQ(mu, nu) = XQ(nu, mu) = X(row, Q);
            const Eigen::MatrixXd M = Uw.transpose() * XQ * Uw; // M(k, l)
            const Eigen::MatrixXd Mt = M.transpose();           // row k r + l = M(k, l)
            cfit.col(Q) = Eigen::Map<const Eigen::VectorXd>(Mt.data(), r * r);
        }
        const Eigen::MatrixXd ctil = transform_aux_columns(cfit, aux, true);

        auto Dleg = metric_leg_derivative(calculator);
        if (!Dleg)
            return std::unexpected("RI-JK Hessian: " + Dleg.error());
        const std::array<Eigen::MatrixXd, 3> &D = *Dleg;

        // T^q_P = ip1^q_P U, column 3P + q, held whole (3 naux nb r). The
        // ip1 pass is striped over aux shells; the k stream below reads every
        // column, so T is summed onto every rank.
        Eigen::MatrixXd T = Eigen::MatrixXd::Zero(nb * r, 3 * naux);
        auto oki = for_each_3c_ip1_block(
            calculator, stripe,
            [&](std::size_t K, const std::vector<Eigen::MatrixXd> &ip1)
            {
                for (std::size_t c = 0; 3 * c < ip1.size(); ++c)
                    for (int q = 0; q < 3; ++q)
                    {
                        const Eigen::Index col = 3 * static_cast<Eigen::Index>(aux.offsets[K] + c) + q;
                        Eigen::Map<Eigen::MatrixXd>(T.col(col).data(), nb, r).noalias() = ip1[3 * c + q] * U;
                    }
            });
        if (!oki)
            return std::unexpected("RI-JK Hessian: " + oki.error());
        sum_over_ranks(T);

        // Stream over k: rows l·3N + x of R hold r^x_kl on the Cartesian aux.
        //   ρ^x_kl,P = Σ_{μ on a} [u_k(μ) T^q_P(μ,l) + u_l(μ) T^q_P(μ,k)] − [P on a] Σ_all
        //   r^x_kl   = ρ^x_kl − V^x c̃_kl
        // The Coulomb residual is Σ_k s_k r_kk.
        const auto gram = [&](const Eigen::MatrixXd &Rc)
        {
            return apply_metric_to_rows(transform_aux_columns(Rc, aux, false), *calculator._ri_metric_factor, false);
        };
        // k is striped over ranks: Rcoul and the exchange Gram are summed
        // over ranks after the loop (the frozen part of H already was).
        Eigen::MatrixXd Rcoul = Eigen::MatrixXd::Zero(ncoord, naux);
        Eigen::MatrixXd Hx = Eigen::MatrixXd::Zero(ncoord, ncoord);
        std::vector<Eigen::MatrixXd> gram_l(static_cast<std::size_t>(r));
        for (Eigen::Index k = 0; k < r; ++k)
        {
            if (!stripe.owns(static_cast<std::size_t>(k)))
                continue;
            Eigen::MatrixXd R(r * ncoord, naux);
#pragma omp parallel
            {
                Eigen::MatrixXd acc(r, static_cast<Eigen::Index>(natoms));
#pragma omp for schedule(static)
                for (Eigen::Index Pa = 0; Pa < naux; ++Pa)
                    for (int q = 0; q < 3; ++q)
                    {
                        const Eigen::Map<const Eigen::MatrixXd> Tq(T.col(3 * Pa + q).data(), nb, r);
                        acc.setZero();
                        for (Eigen::Index mu = 0; mu < nb; ++mu)
                            acc.col(static_cast<Eigen::Index>(ao_atom[mu])) +=
                                U(mu, k) * Tq.row(mu).transpose() + Tq(mu, k) * U.row(mu).transpose();
                        const Eigen::VectorXd tot = acc.rowwise().sum();
                        const auto atomP = static_cast<Eigen::Index>(aux_atom[Pa]);
                        for (Eigen::Index a = 0; a < static_cast<Eigen::Index>(natoms); ++a)
                        {
                            Eigen::VectorXd v = acc.col(a);
                            if (a == atomP)
                                v -= tot;
                            for (Eigen::Index l = 0; l < r; ++l)
                                R(l * ncoord + 3 * a + q, Pa) = v(l);
                        }
                    }
            }
            // − V^x c̃_kl: [P on a] (D^q c̃)_P + Σ_{Q on a} D^q(Q,P) c̃_Q.
            const Eigen::MatrixXd Ck = ctil.middleRows(k * r, r); // r × naux
            for (int q = 0; q < 3; ++q)
            {
                const Eigen::MatrixXd G1 = Ck * D[q].transpose();
                // Each atom writes its own rows of R.
#pragma omp parallel for schedule(dynamic)
                for (std::size_t a = 0; a < natoms; ++a)
                {
                    const auto &idx = aux_on[a];
                    if (idx.empty())
                        continue;
                    Eigen::MatrixXd G = Ck(Eigen::all, idx) * D[q](idx, Eigen::all);
                    for (const Eigen::Index Pa : idx)
                        G.col(Pa) += G1.col(Pa);
                    for (Eigen::Index l = 0; l < r; ++l)
                        R.row(l * ncoord + 3 * static_cast<Eigen::Index>(a) + q) -= G.row(l);
                }
            }
            Rcoul += s(k) * R.middleRows(k * ncoord, ncoord);
            const Eigen::MatrixXd S = gram(R);
            // One product per l in parallel, summed in l order: the same H
            // at any thread count.
#pragma omp parallel for schedule(static)
            for (Eigen::Index l = 0; l < r; ++l)
            {
                const auto Sl = S.middleRows(l * ncoord, ncoord);
                gram_l[static_cast<std::size_t>(l)].noalias() = (-0.5 * s(k) * s(l)) * (Sl * Sl.transpose());
            }
            for (const auto &g : gram_l)
                Hx += g;
        }
        sum_over_ranks(Rcoul);
        sum_over_ranks(Hx);
        H += Hx;
        const Eigen::MatrixXd Sc = gram(Rcoul);
        H.noalias() += Sc * Sc.transpose();
        return H;
    }

    std::expected<std::vector<Eigen::MatrixXd>, std::string> build_ri_derivative_fock(
        const HartreeFock::Calculator &calculator, const std::vector<const Eigen::MatrixXd *> &densities)
    {
        std::vector<HartreeFock::Integrals::FockChannel> channels(densities.size());
        for (std::size_t m = 0; m < densities.size(); ++m)
            channels[m] = {densities[m], 1.0, densities[m], -0.5};
        return build_ri_derivative_fock(calculator, channels);
    }

    std::expected<std::vector<Eigen::MatrixXd>, std::string> build_ri_derivative_fock(
        const HartreeFock::Calculator &calculator, const std::vector<HartreeFock::Integrals::FockChannel> &channels)
    {
        if (!calculator._ri_aux_basis || !calculator._ri_metric_factor)
            return std::unexpected("RI derivative Fock: the RI cache is not ready.");
        const auto &aux = *calculator._ri_aux_basis;
        const auto nb = static_cast<Eigen::Index>(calculator._shells.nbasis());
        const Eigen::Index npair = nb * (nb + 1) / 2;
        const auto naux = static_cast<Eigen::Index>(aux.nfunctions);
        const std::size_t natoms = calculator._molecule.natoms, nd = channels.size();
        const auto ncoord = static_cast<Eigen::Index>(3 * natoms);
        // Pj must be symmetric; Pk symmetric (s = +1) or antisymmetric
        // (s = −1). The K^x assembly is M + s Mᵀ − (N + s Nᵀ); any other Pk
        // would come back silently wrong, so it is refused.
        const auto parity = [&](const Eigen::MatrixXd &D) -> int
        {
            const double tol = 1e-12 * std::max(1.0, D.cwiseAbs().maxCoeff());
            if ((D - D.transpose()).cwiseAbs().maxCoeff() <= tol)
                return 1;
            if ((D + D.transpose()).cwiseAbs().maxCoeff() <= tol)
                return -1;
            return 0;
        };
        std::vector<int> sk(nd, 1);
        for (std::size_t m = 0; m < nd; ++m)
        {
            const auto &ch = channels[m];
            for (const Eigen::MatrixXd *D : {ch.Pj, ch.Pk})
                if (D && (D->rows() != nb || D->cols() != nb))
                    return std::unexpected("RI derivative Fock: densities must be Cartesian nb × nb.");
            if (ch.Pj && parity(*ch.Pj) != 1)
                return std::unexpected("RI derivative Fock: a Coulomb density must be symmetric.");
            if (ch.Pk && (sk[m] = parity(*ch.Pk)) == 0)
                return std::unexpected("RI derivative Fock: an exchange density must be symmetric or antisymmetric.");
        }
        const HartreeFock::Mpi::Stripe stripe;

        // Every leg Cartesian (docs/RI_JK_HESSIAN.md, "The math"). The
        // fit is (μλ|νσ) = Σ_cd J_c(μλ) M_cd J_d(νσ), M = Tᵀ V⁻¹ T on the
        // Cartesian aux (T = aux cart_to_sph, identity for a Cartesian fit), so
        // with Ỹ = J M and c̃[D] = M ρ[D]:
        //   J^x = Σ_P ∂J_P c̃_P + Σ_P Ỹ_P r^x_P,   r^x = ρ^x − V^x c̃
        //   K^x = Σ_P (∂J_P D Ỹ_P + Ỹ_P D ∂J_P) − Σ_PQ V^x_PQ Ỹ_P D Ỹ_Q
        //   G^x = cj J^x[Pj] + ck K^x[Pk]   (per channel)
        const Eigen::MatrixXd Yt = transform_aux_columns(
            apply_metric_to_rows(
                apply_metric_to_rows(
                    transform_aux_columns(compute_3c_eri_cartesian(calculator, HartreeFock::ERIKernel::Coulomb, 0.0),
                                          aux),
                    *calculator._ri_metric_factor, false),
                *calculator._ri_metric_factor, true),
            aux, true); // packed Cartesian pair × Cartesian aux
        const auto unpack = [&](Eigen::Index P)
        {
            Eigen::MatrixXd Y(nb, nb);
            for (Eigen::Index mu = 0, row = 0; mu < nb; ++mu)
                for (Eigen::Index nu = 0; nu <= mu; ++nu, ++row)
                    Y(mu, nu) = Y(nu, mu) = Yt(row, P);
            return Y;
        };

        std::vector<std::size_t> ao_atom(static_cast<std::size_t>(nb)), aux_atom(static_cast<std::size_t>(naux)),
            aux_shell(static_cast<std::size_t>(naux));
        std::vector<std::vector<Eigen::Index>> ao_on(natoms), aux_on(natoms);
        for (const auto &v : calculator._shells._basis_functions)
            ao_atom[v._index] = v._shell->_atom_index;
        for (Eigen::Index mu = 0; mu < nb; ++mu)
            ao_on[ao_atom[mu]].push_back(mu);
        for (std::size_t K = 0; K < aux.shells.size(); ++K)
        {
            const std::size_t end = K + 1 < aux.shells.size() ? aux.offsets[K + 1] : aux.nfunctions;
            for (std::size_t P = aux.offsets[K]; P < end; ++P)
            {
                aux_atom[P] = aux.shells[K]._atom_index, aux_shell[P] = K;
                aux_on[aux_atom[P]].push_back(static_cast<Eigen::Index>(P));
            }
        }

        // c̃ for every Coulomb density (column m): Σ_λσ D_λσ Ỹ_P(λσ), packed
        // weight 2 (symmetric Pj); zero for a channel without one.
        Eigen::MatrixXd dpk = Eigen::MatrixXd::Zero(npair, static_cast<Eigen::Index>(nd));
        for (std::size_t m = 0; m < nd; ++m)
            if (channels[m].Pj)
                for (Eigen::Index mu = 0, row = 0; mu < nb; ++mu)
                    for (Eigen::Index nu = 0; nu <= mu; ++nu, ++row)
                        dpk(row, static_cast<Eigen::Index>(m)) = (mu == nu ? 1.0 : 2.0) * (*channels[m].Pj)(mu, nu);
        const Eigen::MatrixXd ctil = Yt.transpose() * dpk; // naux × nd

        // ── Pass over ip1 blocks. With ∂_x J_P = R_a ip1 + ip1ᵀ R_a −
        // [P on a](ip1 + ip1ᵀ) (x = (a, q), R_a keeps atom a's rows) and
        // W_P = D Ỹ_P, per (density, q):
        //   A = Σ_P c̃_P ip1_P            B_a = Σ_{P on a} c̃_P ip1_P
        //   E = Σ_P ip1_P W_P            G_a = Σ_P ip1_Pᵀ R_a W_P
        //   H_a = Σ_{P on a} (ip1_P + ip1_Pᵀ) W_P
        // so Σ_P c̃_P ∂J_P = R_a A + (R_a A)ᵀ − (B_a + B_aᵀ) and
        // Σ_P ∂J_P W_P = R_a E + G_a − H_a. ρ^x_P = 2 u_a − 2 [P on a] Σ_b u_b
        // with u_a = Σ_{μ on a, ν} D_μν ip1_P(μ, ν).
        // Aux shells go to fixed bins summed in bin order, so the result is
        // the same at any thread count (as _compute_derivative_fock).
        // ponytail: dense W_P = D Ỹ_P, nb³ per aux function and density; a
        // low-rank D = U s Uᵀ (P, the field densities) cuts it to nb² r.
        const std::size_t nslot = 2 + 3 * natoms; // A, E, B_a, G_a, H_a
        const auto slot = [&](std::size_t m, int q, std::size_t s) { return (m * 3 + q) * nslot + s; };
        const std::size_t per_bin = sizeof(double) * nd * 3 * nslot * static_cast<std::size_t>(nb * nb);
        const std::size_t n_bins =
            std::clamp<std::size_t>((std::size_t{256} << 20) / std::max<std::size_t>(per_bin, 1), 1, 64);
        std::vector<std::vector<Eigen::MatrixXd>> bins(
            n_bins, std::vector<Eigen::MatrixXd>(nd * 3 * nslot, Eigen::MatrixXd::Zero(nb, nb)));
        Eigen::MatrixXd rho = Eigen::MatrixXd::Zero(naux, static_cast<Eigen::Index>(nd) * ncoord);
        const block::Layout layout(calculator._shells, aux);
        const std::size_t nshells = aux.shells.size();
#pragma omp parallel
        {
            HartreeFock::Integrals::HgpDerivBlockKernel kern;
            std::vector<Eigen::MatrixXd> ip1;
            Eigen::VectorXd ua(static_cast<Eigen::Index>(natoms));
#pragma omp for schedule(dynamic, 1)
            for (std::size_t bin = 0; bin < n_bins; ++bin)
            {
                auto &S = bins[bin];
                for (std::size_t K = bin; K < nshells; K += n_bins)
                {
                    if (!stripe.owns(K))
                        continue;
                    fill_ip1_block(layout, aux, K, nb, kern, ip1);
                    for (std::size_t cc = 0; 3 * cc < ip1.size(); ++cc)
                    {
                        const auto P = static_cast<Eigen::Index>(aux.offsets[K] + cc);
                        const std::size_t atomP = aux_atom[P];
                        const Eigen::MatrixXd YP = unpack(P);
                        for (std::size_t m = 0; m < nd; ++m)
                        {
                            const Eigen::MatrixXd *Dj = channels[m].Pj, *Dk = channels[m].Pk;
                            const double c = ctil(P, static_cast<Eigen::Index>(m));
                            Eigen::MatrixXd W;
                            if (Dk)
                                W.noalias() = *Dk * YP;
                            for (int q = 0; q < 3; ++q)
                            {
                                const Eigen::MatrixXd &g = ip1[3 * cc + q];
                                if (Dj)
                                {
                                    S[slot(m, q, 0)] += c * g;
                                    S[slot(m, q, 2 + atomP)] += c * g;
                                    const Eigen::VectorXd u = Dj->cwiseProduct(g).rowwise().sum();
                                    ua.setZero();
                                    for (Eigen::Index mu = 0; mu < nb; ++mu)
                                        ua(static_cast<Eigen::Index>(ao_atom[mu])) += u(mu);
                                    const double tot = ua.sum();
                                    for (std::size_t a = 0; a < natoms; ++a)
                                        rho(P, static_cast<Eigen::Index>(m) * ncoord + static_cast<Eigen::Index>(3 * a) +
                                                   q) = 2.0 * ua(static_cast<Eigen::Index>(a)) -
                                                        (a == atomP ? 2.0 * tot : 0.0);
                                }
                                if (!Dk)
                                    continue;
                                const Eigen::MatrixXd E = g * W;
                                S[slot(m, q, 1)] += E;
                                Eigen::MatrixXd F = Eigen::MatrixXd::Zero(nb, nb); // ip1ᵀ W
                                for (std::size_t a = 0; a < natoms; ++a)
                                {
                                    const auto &rows = ao_on[a];
                                    const Eigen::MatrixXd Ga = g(rows, Eigen::all).transpose() * W(rows, Eigen::all);
                                    S[slot(m, q, 2 + natoms + a)] += Ga;
                                    F += Ga;
                                }
                                S[slot(m, q, 2 + 2 * natoms + atomP)] += E + F;
                            }
                        }
                    }
                }
            }
        }
        std::vector<Eigen::MatrixXd> acc = std::move(bins[0]);
        for (std::size_t b = 1; b < n_bins; ++b)
            for (std::size_t i = 0; i < acc.size(); ++i)
                acc[i] += bins[b][i];
        bins.clear();
        sum_over_ranks(rho);

        auto Dleg = metric_leg_derivative(calculator);
        if (!Dleg)
            return std::unexpected("RI derivative Fock: " + Dleg.error());
        const std::array<Eigen::MatrixXd, 3> &Dq = *Dleg;

        // Partial G on this rank (K1, J1 from its aux shells; J2, K2 from its
        // aux functions), summed over ranks at the end.
        std::vector<Eigen::MatrixXd> G(static_cast<std::size_t>(ncoord) * nd);
        const auto rows_of = [&](const Eigen::MatrixXd &X, std::size_t a)
        {
            Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nb, nb);
            R(ao_on[a], Eigen::all) = X(ao_on[a], Eigen::all);
            return R;
        };
        for (std::size_t m = 0; m < nd; ++m)
        {
            const auto &ch = channels[m];
            const double s = sk[m];
            const Eigen::VectorXd c = ctil.col(static_cast<Eigen::Index>(m));
            // r^x = ρ^x − V^x c̃, rows of other ranks' aux functions zeroed.
            Eigen::MatrixXd r = rho.middleCols(static_cast<Eigen::Index>(m) * ncoord, ncoord);
            for (int q = 0; q < 3; ++q)
            {
                const Eigen::VectorXd G1 = Dq[q] * c;
                for (std::size_t a = 0; a < natoms; ++a)
                {
                    const auto &idx = aux_on[a];
                    const auto x = static_cast<Eigen::Index>(3 * a) + q;
                    if (idx.empty())
                        continue;
                    r.col(x) -= Dq[q](idx, Eigen::all).transpose() * c(idx);
                    for (const Eigen::Index P : idx)
                        r(P, x) -= G1(P);
                }
            }
            for (Eigen::Index P = 0; P < naux; ++P)
                if (!stripe.owns(aux_shell[P]))
                    r.row(P).setZero();
            const Eigen::MatrixXd J2 = Yt * r; // packed × 3N

#pragma omp parallel for schedule(dynamic)
            for (Eigen::Index x = 0; x < ncoord; ++x)
            {
                const auto a = static_cast<std::size_t>(x / 3);
                const int q = static_cast<int>(x % 3);
                const Eigen::MatrixXd RA = rows_of(acc[slot(m, q, 0)], a);
                const Eigen::MatrixXd &Ba = acc[slot(m, q, 2 + a)];
                const Eigen::MatrixXd Mx = rows_of(acc[slot(m, q, 1)], a) + acc[slot(m, q, 2 + natoms + a)] -
                                           acc[slot(m, q, 2 + 2 * natoms + a)];
                // K2: N = Σ_{P on a} Ỹ_P D Z^q_P, Z^q_P = Σ_Q D^q(P,Q) Ỹ_Q;
                // the V^x term is N + s Nᵀ.
                Eigen::MatrixXd N = Eigen::MatrixXd::Zero(nb, nb);
                for (const Eigen::Index P : ch.Pk ? aux_on[a] : std::vector<Eigen::Index>{})
                {
                    if (!stripe.owns(aux_shell[P]))
                        continue;
                    const Eigen::VectorXd z = Yt * Dq[q].row(P).transpose();
                    Eigen::MatrixXd Z(nb, nb);
                    for (Eigen::Index mu = 0, row = 0; mu < nb; ++mu)
                        for (Eigen::Index nu = 0; nu <= mu; ++nu, ++row)
                            Z(mu, nu) = Z(nu, mu) = z(row);
                    N += unpack(P) * *ch.Pk * Z;
                }
                Eigen::MatrixXd out = Eigen::MatrixXd::Zero(nb, nb);
                if (ch.Pj)
                {
                    out = ch.cj * (RA + RA.transpose() - Ba - Ba.transpose());
                    for (Eigen::Index mu = 0, row = 0; mu < nb; ++mu)
                        for (Eigen::Index nu = 0; nu <= mu; ++nu, ++row)
                        {
                            out(mu, nu) += ch.cj * J2(row, x);
                            if (nu != mu)
                                out(nu, mu) += ch.cj * J2(row, x);
                        }
                }
                if (ch.Pk)
                    out += ch.ck * (Mx + s * Mx.transpose() - (N + s * N.transpose()));
                G[static_cast<std::size_t>(x) * nd + m] = std::move(out);
            }
        }
        for (auto &g : G)
            sum_over_ranks(g);
        return G;
    }

    std::vector<RIExchangeTerm> ri_exchange_terms(double c_fr, double c_sr, double omega)
    {
        using K = HartreeFock::ERIKernel;
        const auto zero = [](double x) { return std::abs(x) <= 1.0e-14; };
        const double c_total = c_fr + c_sr; // the short-range (erfc) weight in PySCF's split
        if (zero(c_sr))
            return zero(c_fr) ? std::vector<RIExchangeTerm>{} : std::vector<RIExchangeTerm>{{K::Coulomb, c_fr, 0.0}};
        if (zero(c_fr))
            return {{K::ShortRange, c_total, omega}};
        if (zero(c_total))
            return {{K::LongRange, c_fr, omega}};
        return {{K::Coulomb, c_total, 0.0}, {K::LongRange, c_fr - c_total, omega}};
    }

    RIFit find_ri_fit(const HartreeFock::Calculator &calculator, HartreeFock::ERIKernel kernel, double omega)
    {
        if (kernel == HartreeFock::ERIKernel::Coulomb ||
            (kernel == HartreeFock::ERIKernel::ShortRange && omega <= 0.0))
            return {calculator._ri_pair_factors.size() ? &calculator._ri_pair_factors : nullptr,
                    calculator._ri_metric_factor.get()};
        for (const auto &entry : calculator._ri_pair_factors_attenuated)
            if (entry.kernel == kernel && entry.omega == omega)
                return {&entry.factors, entry.metric.get()};
        return {};
    }

    Eigen::MatrixXd build_ri_imat_from_pair_blocks(
        const HartreeFock::Calculator &calculator,
        const std::vector<PairDensityBlock> &blocks)
    {
        const std::vector<Eigen::MatrixXd> B = build_ri_3index_unpacked(calculator);
        const auto n = static_cast<Eigen::Index>(calculator.working_nbasis());
        const auto naux = static_cast<Eigen::Index>(B.size());
        // imat = Σ_Q B[Q]^T W[Q]: one partial per bin (Q mod kBins, a function
        // of Q only), summed in bin order, so the result is the same at any
        // thread count.
        constexpr Eigen::Index kBins = 64;
        std::vector<Eigen::MatrixXd> part(kBins, Eigen::MatrixXd::Zero(n, n));
        std::vector<Eigen::MatrixXd> W_all(static_cast<std::size_t>(naux));
        for_each_pair_block_w(
            blocks, n, naux,
            [&](Eigen::Index Q, Eigen::MatrixXd &F) { F = B[static_cast<std::size_t>(Q)]; },
            [&](Eigen::Index Q, const Eigen::MatrixXd &W) { W_all[static_cast<std::size_t>(Q)] = W; });
        // Under MPI only this rank's Q are filled (B[Q] and W_all[Q] empty
        // otherwise); the sum over ranks completes imat.
#pragma omp parallel for schedule(static)
        for (Eigen::Index bin = 0; bin < kBins; ++bin)
            for (Eigen::Index Q = bin; Q < naux; Q += kBins)
                if (W_all[static_cast<std::size_t>(Q)].size())
                    part[bin].noalias() += B[static_cast<std::size_t>(Q)].transpose() *
                                           W_all[static_cast<std::size_t>(Q)];
        Eigen::MatrixXd imat = Eigen::MatrixXd::Zero(n, n);
        for (const auto &p : part)
            imat += p;
        sum_over_ranks(imat);
        return imat;
    }

    // B = J V^{-1/2}: the same metric factor the gradient's X uses.
    // Rows are independent, so under MPI each rank fits its own AO pairs
    // and the sum over ranks completes B; serial takes the whole matrix.
    Eigen::MatrixXd fit_pair_factors(const Eigen::MatrixXd &j3c, const MetricFactorization &metric)
    {
        const auto fit = [&](const Eigen::MatrixXd &rows) { return apply_metric_to_rows(rows, metric, false); };
        const HartreeFock::Mpi::Stripe stripe;
        if (stripe.size == 1)
            return fit(j3c);
        std::vector<Eigen::Index> mine;
        for (Eigen::Index r = 0; r < j3c.rows(); ++r)
            if (stripe.owns(static_cast<std::size_t>(r)))
                mine.push_back(r);
        const Eigen::MatrixXd part = fit(j3c(mine, Eigen::all));
        Eigen::MatrixXd B = Eigen::MatrixXd::Zero(j3c.rows(), part.cols());
        B(mine, Eigen::all) = part;
        sum_over_ranks(B);
        return B;
    }

    std::expected<const Eigen::MatrixXd *, std::string> ensure_ri_pair_factors(
        HartreeFock::Calculator &calculator, HartreeFock::ERIKernel kernel, double omega)
    {
        if (auto ready = ensure_ri_3c_ready(calculator); !ready)
            return std::unexpected(ready.error());
        if (kernel == HartreeFock::ERIKernel::Coulomb ||
            (kernel == HartreeFock::ERIKernel::ShortRange && omega <= 0.0))
            return &calculator._ri_pair_factors;
        if (omega <= 0.0)
            return std::unexpected("ensure_ri_pair_factors: a long-range kernel needs omega > 0.");
        for (const auto &entry : calculator._ri_pair_factors_attenuated)
            if (entry.kernel == kernel && entry.omega == omega)
                return &entry.factors;

        auto metric = compute_2c_eri(*calculator._ri_aux_basis, kernel, omega);
        if (!metric)
            return std::unexpected("ensure_ri_pair_factors: " + metric.error());
        auto factor = factorize_2c_metric(*metric, calculator._mp2.ri_lindep);
        if (!factor)
            return std::unexpected("ensure_ri_pair_factors: " + factor.error());
        auto j3c = compute_3c_eri(calculator, kernel, omega);
        if (!j3c)
            return std::unexpected("ensure_ri_pair_factors: " + j3c.error());
        calculator._ri_pair_factors_attenuated.push_back(
            {.kernel = kernel, .omega = omega, .factors = fit_pair_factors(*j3c, *factor),
             .metric = std::make_shared<MetricFactorization>(std::move(*factor))});
        return &calculator._ri_pair_factors_attenuated.back().factors;
    }

    std::expected<void, std::string> ensure_ri_3c_ready(
        HartreeFock::Calculator &calculator)
    {
        auto metric_res = ensure_ri_metric_ready(calculator);
        if (!metric_res)
            return std::unexpected(metric_res.error());

        const std::size_t n_work = calculator.working_nbasis();
        const std::size_t npair = n_work * (n_work + 1) / 2;
        const std::size_t naux = calculator._ri_aux_basis ? calculator._ri_aux_basis->nfit() : 0;
        if (calculator._ri_j3c.rows() != static_cast<Eigen::Index>(npair) ||
            calculator._ri_j3c.cols() != static_cast<Eigen::Index>(naux))
        {
            auto j3c_res = compute_3c_eri(calculator);
            if (!j3c_res)
                return std::unexpected("ensure_ri_3c_ready: " + j3c_res.error());
            calculator._ri_j3c = std::move(*j3c_res);
            calculator._ri_pair_factors.resize(0, 0);
        }
        if (calculator._ri_pair_factors.rows() == calculator._ri_j3c.rows())
            return {};

        calculator._ri_pair_factors = fit_pair_factors(calculator._ri_j3c, *calculator._ri_metric_factor);
        return {};
    }

    const Eigen::MatrixXd &build_ri_pair_factors(const HartreeFock::Calculator &calculator)
    {
        return calculator._ri_pair_factors;
    }

    Eigen::MatrixXd build_ri_mo_block(
        const Eigen::MatrixXd &pair_factors,
        const Eigen::MatrixXd &C_row,
        const Eigen::MatrixXd &C_col)
    {
        const int nb = static_cast<int>(C_row.rows());
        const int nrow = static_cast<int>(C_row.cols());
        const int ncol = static_cast<int>(C_col.cols());
        const int nfit = static_cast<int>(pair_factors.cols());
        const int npq = nrow * ncol;

        // Under MPI each rank sums its own AO pairs; the sum over ranks below
        // completes b_pq.
        const HartreeFock::Mpi::Stripe stripe;
        Eigen::MatrixXd b_pq = Eigen::MatrixXd::Zero(npq, nfit);
        if (nb == 0 || nrow == 0 || ncol == 0 || nfit == 0)
        {
            sum_over_ranks(b_pq);
            return b_pq;
        }

        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        // Precompute the owned (mu, nu, pair_row) list once so each auxiliary Q
        // unpacks into a symmetric nb x nb matrix and runs two BLAS3 DGEMMs:
        //   half(nrow, nb) = C_row^T * B_Q
        //   out_q(nrow, ncol) = half * C_col
        struct OwnedPair
        {
            int mu;
            int nu;
            Eigen::Index row;
        };
        std::vector<OwnedPair> owned;
        owned.reserve(static_cast<std::size_t>(nb) * (nb + 1) / 2);
        std::size_t pair_row = 0;
        for (int mu = 0; mu < nb; ++mu)
            for (int nu = 0; nu <= mu; ++nu, ++pair_row)
                if (stripe.owns(pair_row))
                    owned.push_back({mu, nu, static_cast<Eigen::Index>(pair_row)});

#ifdef USE_OPENMP
#pragma omp parallel
#endif
        {
            Eigen::MatrixXd B_Q = Eigen::MatrixXd::Zero(nb, nb);
            Eigen::MatrixXd half(nrow, nb);
#ifdef USE_OPENMP
#pragma omp for schedule(static)
#endif
            for (int Q = 0; Q < nfit; ++Q)
            {
                const double *pf_col = pair_factors.col(Q).data();
                if (stripe.size > 1)
                    B_Q.setZero();
                for (const auto &p : owned)
                {
                    const double v = pf_col[p.row];
                    B_Q(p.mu, p.nu) = v;
                    B_Q(p.nu, p.mu) = v;
                }
                half.noalias() = C_row.transpose() * B_Q;
                Eigen::Map<RowMat> out_q(b_pq.col(Q).data(), nrow, ncol);
                out_q.noalias() = half * C_col;
            }
        }
        sum_over_ranks(b_pq);
        return b_pq;
    }

    Eigen::MatrixXd fitted_gram(const Eigen::MatrixXd &left, const Eigen::MatrixXd &right)
    {
        const HartreeFock::Mpi::Stripe stripe;
        if (stripe.size == 1)
            return left * right.transpose();
        std::vector<Eigen::Index> mine;
        for (Eigen::Index Q = 0; Q < left.cols(); ++Q)
            if (stripe.owns(static_cast<std::size_t>(Q)))
                mine.push_back(Q);
        Eigen::MatrixXd gram = left(Eigen::all, mine) * right(Eigen::all, mine).transpose();
        sum_over_ranks(gram);
        return gram;
    }

    Eigen::MatrixXd build_ri_j(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &D)
    {
        const Eigen::MatrixXd &pair_factors = build_ri_pair_factors(calculator);
        const Eigen::Index nb = D.rows();
        const Eigen::Index nfit = pair_factors.cols();

        // Under MPI each rank takes its own AO pairs in both passes; c and J
        // are each summed over ranks.
        const HartreeFock::Mpi::Stripe stripe;

        // c_Q = Σ_{μν} B_{(μν),Q} D_{μν}. The packed factors store μ≥ν only, so
        // off-diagonal pairs contribute twice (D symmetric): weight = (μ==ν?1:2).
        // Both products read whole columns of the column-major factors, one
        // per Q, then one row slab per thread: disjoint outputs, so the
        // result is the same at any thread count (Eigen's own threading is
        // off, EIGEN_DONT_PARALLELIZE). This rank's AO pairs only.
        const Eigen::Index npair = pair_factors.rows();
        Eigen::VectorXd w(npair);
        {
            std::size_t pair_row = 0;
            for (Eigen::Index mu = 0; mu < nb; ++mu)
                for (Eigen::Index nu = 0; nu <= mu; ++nu, ++pair_row)
                    w(static_cast<Eigen::Index>(pair_row)) =
                        stripe.owns(pair_row) ? (mu == nu ? 1.0 : 2.0) * D(mu, nu) : 0.0;
        }
        Eigen::RowVectorXd c(nfit);
#pragma omp parallel for schedule(static)
        for (Eigen::Index Q = 0; Q < nfit; ++Q)
            c(Q) = pair_factors.col(Q).dot(w);
        sum_over_ranks(c);

        // J_{μν} = Σ_Q B_{(μν),Q} c_Q; scatter to both (μ,ν) and (ν,μ).
        Eigen::VectorXd j(npair);
        constexpr Eigen::Index kSlab = 256;
#pragma omp parallel for schedule(static)
        for (Eigen::Index r0 = 0; r0 < npair; r0 += kSlab)
        {
            const Eigen::Index len = std::min(kSlab, npair - r0);
            j.segment(r0, len).noalias() = pair_factors.middleRows(r0, len) * c.transpose();
        }
        Eigen::MatrixXd J = Eigen::MatrixXd::Zero(nb, nb);
        std::size_t pair_row = 0;
        for (Eigen::Index mu = 0; mu < nb; ++mu)
            for (Eigen::Index nu = 0; nu <= mu; ++nu, ++pair_row)
            {
                if (!stripe.owns(pair_row))
                    continue;
                const double val = j(static_cast<Eigen::Index>(pair_row));
                J(mu, nu) = val;
                J(nu, mu) = val;
            }
        sum_over_ranks(J);
        return J;
    }

    std::vector<Eigen::MatrixXd> build_ri_3index_unpacked(
        const HartreeFock::Calculator &calculator)
    {
        return build_ri_3index_unpacked(calculator, build_ri_pair_factors(calculator));
    }

    std::vector<Eigen::MatrixXd> build_ri_3index_unpacked(
        const HartreeFock::Calculator &calculator, const Eigen::MatrixXd &pair_factors)
    {
        const Eigen::Index nb =
            static_cast<Eigen::Index>(calculator.working_nbasis());
        const Eigen::Index naux = pair_factors.cols();

        // Under MPI only this rank's Q are allocated; the others stay empty
        // (0×0), so the list keeps its Q indexing and memory drops by 1/size.
        // Consumers skip empty entries and sum their result over ranks.
        const HartreeFock::Mpi::Stripe stripe;
        // Each Q unpacks its own contiguous column of the column-major
        // factors into its own matrix: threaded, no shared writes.
        std::vector<Eigen::MatrixXd> B(static_cast<std::size_t>(naux));
#pragma omp parallel for schedule(static)
        for (Eigen::Index Q = 0; Q < naux; ++Q)
        {
            if (!stripe.owns(static_cast<std::size_t>(Q)))
                continue;
            Eigen::MatrixXd &BQ = B[static_cast<std::size_t>(Q)];
            BQ.resize(nb, nb);
            const double *col = pair_factors.col(Q).data();
            for (Eigen::Index mu = 0; mu < nb; ++mu)
                for (Eigen::Index nu = 0; nu <= mu; ++nu)
                    BQ(mu, nu) = BQ(nu, mu) = *col++;
        }
        return B;
    }

    Eigen::MatrixXd build_ri_k(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &D,
        const std::vector<Eigen::MatrixXd> *unpacked)
    {
        const Eigen::Index nb = D.rows();

        Eigen::MatrixXd K = Eigen::MatrixXd::Zero(nb, nb);
        if (D.cwiseAbs().maxCoeff() == 0.0)
            return K;

        const Eigen::MatrixXd *packed_factors = nullptr;
        const HartreeFock::Mpi::Stripe stripe;
        std::vector<std::size_t> mine;
        if (unpacked)
        {
            for (std::size_t Q = 0; Q < unpacked->size(); ++Q)
                if ((*unpacked)[Q].size())
                    mine.push_back(Q);
        }
        else
        {
            // Stream B_Q on-the-fly from packed pair_factors instead of
            // allocating and writing the entire O(naux * nb^2) tensor.
            packed_factors = &build_ri_pair_factors(calculator);
            const std::size_t naux = static_cast<std::size_t>(packed_factors->cols());
            mine.reserve(naux);
            for (std::size_t Q = 0; Q < naux; ++Q)
                if (stripe.owns(Q))
                    mine.push_back(Q);
        }

        // B2 (docs/ERI_FOCK_BLAS_SCOPE.md): factor D = X s Xᵀ over its
        // nonzero eigenvalues, so K = Σ_Q (B_Q X) s (B_Q X)ᵀ costs rank/nb of
        // the dense form. An SCF density has rank n_occ; any other density
        // (SAD guess, CASSCF, response trials) stays exact. A density that is
        // not symmetric takes the dense form.
        Eigen::Index rank = nb;
        Eigen::MatrixXd X;
        Eigen::VectorXd s;
        if (symmetric_low_rank(D, X, s))
            rank = X.cols();

        // K = Σ_Q (B_Q L)(B_Q R)ᵀ: low rank L = X s, R = X; dense L = D,
        // R = I (K_{μν} = Σ_{λσ} B_{μλ} D_{λσ} B_{νσ}). The factors of a chunk
        // of Q are stacked side by side (one thread per Q, disjoint columns)
        // and K gains left·rightᵀ one row slab per thread: no shared writes,
        // chunks in Q order, so K is the same at any thread count (Eigen's own
        // threading is off). A chunk is ~64 MB of factors. Empty B[Q] belong
        // to other ranks (build_ri_3index_unpacked); the sum over ranks
        // completes K.
        const bool low_rank = rank < nb;
        const bool psd_low_rank = low_rank && s.minCoeff() > 0.0;
        const Eigen::Index width = low_rank ? rank : nb;
        const Eigen::MatrixXd X_eval = psd_low_rank
                                           ? Eigen::MatrixXd(X * s.cwiseSqrt().asDiagonal())
                                           : X;
        const auto per_q = static_cast<std::size_t>(nb * width);
        const std::size_t chunk = std::max<std::size_t>(
            1, (std::size_t{8} << 20) / std::max<std::size_t>(1, (psd_low_rank ? 1 : 2) * per_q));
        Eigen::MatrixXd left, right;
        for (std::size_t q0 = 0; q0 < mine.size(); q0 += chunk)
        {
            const auto nq = static_cast<Eigen::Index>(std::min(chunk, mine.size() - q0));
            right.resize(nb, nq * width);
            if (!psd_low_rank)
                left.resize(nb, nq * width);
#pragma omp parallel
            {
                Eigen::MatrixXd bq_scratch;
                if (!unpacked)
                    bq_scratch.resize(nb, nb);
#pragma omp for schedule(static)
                for (Eigen::Index i = 0; i < nq; ++i)
                {
                    const std::size_t Q = mine[q0 + static_cast<std::size_t>(i)];
                    const Eigen::MatrixXd *BQ_ptr = nullptr;
                    if (unpacked)
                    {
                        BQ_ptr = &(*unpacked)[Q];
                    }
                    else
                    {
                        const double *col = packed_factors->col(static_cast<Eigen::Index>(Q)).data();
                        for (Eigen::Index mu = 0; mu < nb; ++mu)
                            for (Eigen::Index nu = 0; nu <= mu; ++nu)
                                bq_scratch(mu, nu) = bq_scratch(nu, mu) = *col++;
                        BQ_ptr = &bq_scratch;
                    }
                    const Eigen::MatrixXd &BQ = *BQ_ptr;
                    if (psd_low_rank)
                    {
                        right.middleCols(i * width, width).noalias() = BQ * X_eval;
                    }
                    else if (low_rank)
                    {
                        auto R = right.middleCols(i * width, width);
                        R.noalias() = BQ * X;
                        left.middleCols(i * width, width).noalias() = R * s.asDiagonal();
                    }
                    else
                    {
                        right.middleCols(i * width, width) = BQ;
                        left.middleCols(i * width, width).noalias() = BQ * D;
                    }
                }
            }
            const Eigen::MatrixXd &L_mat = psd_low_rank ? right : left;
            constexpr Eigen::Index kSlab = 32;
#pragma omp parallel for schedule(static)
            for (Eigen::Index r0 = 0; r0 < nb; r0 += kSlab)
            {
                const Eigen::Index len = std::min(kSlab, nb - r0);
                K.middleRows(r0, len).noalias() += L_mat.middleRows(r0, len) * right.transpose();
            }
        }
        sum_over_ranks(K);
        return K;
    }

    Eigen::MatrixXd build_ri_fock_rhf(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &D)
    {
        const Eigen::MatrixXd J = build_ri_j(calculator, D);
        const Eigen::MatrixXd K = build_ri_k(calculator, D, nullptr);
        return J - 0.5 * K;
    }

    std::pair<Eigen::MatrixXd, Eigen::MatrixXd> build_ri_fock_uhf(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &Pa,
        const Eigen::MatrixXd &Pb)
    {
        // G_sigma = J(Pa + Pb) - K(P_sigma). Coulomb from the TOTAL density,
        // exchange per-spin, no 1/2 (see the header note). One unpacked tensor
        // shared across both exchange builds.
        const std::vector<Eigen::MatrixXd> unpacked =
            build_ri_3index_unpacked(calculator);
        const Eigen::MatrixXd J = build_ri_j(calculator, Pa + Pb);
        const Eigen::MatrixXd Ka = build_ri_k(calculator, Pa, &unpacked);
        const Eigen::MatrixXd Kb = build_ri_k(calculator, Pb, &unpacked);
        return {J - Ka, J - Kb};
    }
} // namespace HartreeFock::Correlation::RI
