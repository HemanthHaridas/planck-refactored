#ifndef DFT_AO_GRID_H
#define DFT_AO_GRID_H

#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/grid.h"
#include "base/types.h"

#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace DFT
{

    namespace detail
    {

        inline double ao_integer_power(double value, int exponent)
        {
            double result = 1.0;
            for (int i = 0; i < exponent; ++i)
                result *= value;
            return result;
        }

        inline void evaluate_contracted_gaussian_on_grid(
            const HartreeFock::ContractedView &basis_function,
            const Eigen::Ref<const Eigen::MatrixXd> &grid_points,
            Eigen::Ref<Eigen::VectorXd> values,
            Eigen::Ref<Eigen::VectorXd> grad_x,
            Eigen::Ref<Eigen::VectorXd> grad_y,
            Eigen::Ref<Eigen::VectorXd> grad_z)
        {
            // Evaluate one Cartesian contracted AO and its first derivatives on
            // every quadrature point. The DFT stack reuses this same object for
            // density assembly, KS matrix construction, and analytic XC terms.
            const Eigen::Vector3d center = basis_function.center();
            const int lx = basis_function._cartesian.x();
            const int ly = basis_function._cartesian.y();
            const int lz = basis_function._cartesian.z();

            const auto exponents = basis_function.exponents();
            const auto coefficients = basis_function.coefficients();
            const auto normalizations = basis_function.normalizations();
            const double component_norm = basis_function._component_norm;

            for (Eigen::Index point_index = 0; point_index < grid_points.rows(); ++point_index)
            {
                const double dx = grid_points(point_index, 0) - center.x();
                const double dy = grid_points(point_index, 1) - center.y();
                const double dz = grid_points(point_index, 2) - center.z();
                const double r2 = dx * dx + dy * dy + dz * dz;

                const double x_l = ao_integer_power(dx, lx);
                const double y_l = ao_integer_power(dy, ly);
                const double z_l = ao_integer_power(dz, lz);
                const double x_lm1 = (lx > 0) ? ao_integer_power(dx, lx - 1) : 0.0;
                const double y_lm1 = (ly > 0) ? ao_integer_power(dy, ly - 1) : 0.0;
                const double z_lm1 = (lz > 0) ? ao_integer_power(dz, lz - 1) : 0.0;
                const double x_lp1 = x_l * dx;
                const double y_lp1 = y_l * dy;
                const double z_lp1 = z_l * dz;

                double value = 0.0;
                double dphi_dx = 0.0;
                double dphi_dy = 0.0;
                double dphi_dz = 0.0;

                for (std::size_t primitive = 0; primitive < exponents.size(); ++primitive)
                {
                    const double alpha = exponents[primitive];
                    const double prefactor =
                        component_norm *
                        coefficients[primitive] *
                        normalizations[primitive] *
                        std::exp(-alpha * r2);

                    const double yz = y_l * z_l;
                    const double xz = x_l * z_l;
                    const double xy = x_l * y_l;

                    value += prefactor * x_l * yz;

                    dphi_dx += prefactor *
                               ((lx > 0 ? static_cast<double>(lx) * x_lm1 * yz : 0.0) - 2.0 * alpha * x_lp1 * yz);
                    dphi_dy += prefactor *
                               ((ly > 0 ? static_cast<double>(ly) * y_lm1 * xz : 0.0) - 2.0 * alpha * y_lp1 * xz);
                    dphi_dz += prefactor *
                               ((lz > 0 ? static_cast<double>(lz) * z_lm1 * xy : 0.0) - 2.0 * alpha * z_lp1 * xy);
                }

                values(point_index) = value;
                grad_x(point_index) = dphi_dx;
                grad_y(point_index) = dphi_dy;
                grad_z(point_index) = dphi_dz;
            }
        }

        inline void evaluate_contracted_gaussian_hessian_on_grid(
            const HartreeFock::ContractedView &basis_function,
            const Eigen::MatrixXd &grid_points,
            Eigen::Ref<Eigen::VectorXd> h_xx,
            Eigen::Ref<Eigen::VectorXd> h_xy,
            Eigen::Ref<Eigen::VectorXd> h_xz,
            Eigen::Ref<Eigen::VectorXd> h_yy,
            Eigen::Ref<Eigen::VectorXd> h_yz,
            Eigen::Ref<Eigen::VectorXd> h_zz)
        {
            const Eigen::Vector3d center = basis_function.center();
            const int lx = basis_function._cartesian.x();
            const int ly = basis_function._cartesian.y();
            const int lz = basis_function._cartesian.z();

            const auto exponents = basis_function.exponents();
            const auto coefficients = basis_function.coefficients();
            const auto normalizations = basis_function.normalizations();
            const double component_norm = basis_function._component_norm;

            for (Eigen::Index point_index = 0; point_index < grid_points.rows(); ++point_index)
            {
                const double dx = grid_points(point_index, 0) - center.x();
                const double dy = grid_points(point_index, 1) - center.y();
                const double dz = grid_points(point_index, 2) - center.z();
                const double r2 = dx * dx + dy * dy + dz * dz;

                const double x_l = ao_integer_power(dx, lx);
                const double y_l = ao_integer_power(dy, ly);
                const double z_l = ao_integer_power(dz, lz);
                const double x_lm1 = (lx > 0) ? ao_integer_power(dx, lx - 1) : 0.0;
                const double y_lm1 = (ly > 0) ? ao_integer_power(dy, ly - 1) : 0.0;
                const double z_lm1 = (lz > 0) ? ao_integer_power(dz, lz - 1) : 0.0;
                const double x_lm2 = (lx > 1) ? ao_integer_power(dx, lx - 2) : 0.0;
                const double y_lm2 = (ly > 1) ? ao_integer_power(dy, ly - 2) : 0.0;
                const double z_lm2 = (lz > 1) ? ao_integer_power(dz, lz - 2) : 0.0;
                const double x_lp1 = x_l * dx;
                const double y_lp1 = y_l * dy;
                const double z_lp1 = z_l * dz;

                double dxx = 0.0;
                double dxy = 0.0;
                double dxz = 0.0;
                double dyy = 0.0;
                double dyz = 0.0;
                double dzz = 0.0;

                for (std::size_t primitive = 0; primitive < exponents.size(); ++primitive)
                {
                    const double alpha = exponents[primitive];
                    const double prefactor =
                        component_norm *
                        coefficients[primitive] *
                        normalizations[primitive] *
                        std::exp(-alpha * r2);

                    const double yz = y_l * z_l;
                    const double xz = x_l * z_l;
                    const double xy = x_l * y_l;

                    const double T = x_l * yz;

                    const double Tx =
                        (lx > 0 ? static_cast<double>(lx) * x_lm1 * yz : 0.0);
                    const double Ty =
                        (ly > 0 ? static_cast<double>(ly) * y_lm1 * xz : 0.0);
                    const double Tz =
                        (lz > 0 ? static_cast<double>(lz) * z_lm1 * xy : 0.0);

                    const double Txx =
                        (lx > 1 ? static_cast<double>(lx * (lx - 1)) * x_lm2 * yz : 0.0);
                    const double Tyy =
                        (ly > 1 ? static_cast<double>(ly * (ly - 1)) * y_lm2 * xz : 0.0);
                    const double Tzz =
                        (lz > 1 ? static_cast<double>(lz * (lz - 1)) * z_lm2 * xy : 0.0);

                    const double Txy =
                        (lx > 0 && ly > 0)
                            ? static_cast<double>(lx * ly) * x_lm1 * y_lm1 * z_l
                            : 0.0;
                    const double Txz =
                        (lx > 0 && lz > 0)
                            ? static_cast<double>(lx * lz) * x_lm1 * y_l * z_lm1
                            : 0.0;
                    const double Tyz =
                        (ly > 0 && lz > 0)
                            ? static_cast<double>(ly * lz) * x_l * y_lm1 * z_lm1
                            : 0.0;

                    const double pref_x = -2.0 * alpha * dx * prefactor;
                    const double pref_y = -2.0 * alpha * dy * prefactor;
                    const double pref_z = -2.0 * alpha * dz * prefactor;

                    const double pref_xx =
                        (-2.0 * alpha + 4.0 * alpha * alpha * dx * dx) * prefactor;
                    const double pref_yy =
                        (-2.0 * alpha + 4.0 * alpha * alpha * dy * dy) * prefactor;
                    const double pref_zz =
                        (-2.0 * alpha + 4.0 * alpha * alpha * dz * dz) * prefactor;

                    const double pref_xy = 4.0 * alpha * alpha * dx * dy * prefactor;
                    const double pref_xz = 4.0 * alpha * alpha * dx * dz * prefactor;
                    const double pref_yz = 4.0 * alpha * alpha * dy * dz * prefactor;

                    dxx += pref_xx * T + 2.0 * pref_x * Tx + prefactor * Txx;
                    dyy += pref_yy * T + 2.0 * pref_y * Ty + prefactor * Tyy;
                    dzz += pref_zz * T + 2.0 * pref_z * Tz + prefactor * Tzz;

                    dxy += pref_xy * T + pref_x * Ty + pref_y * Tx + prefactor * Txy;
                    dxz += pref_xz * T + pref_x * Tz + pref_z * Tx + prefactor * Txz;
                    dyz += pref_yz * T + pref_y * Tz + pref_z * Ty + prefactor * Tyz;
                }

                h_xx(point_index) = dxx;
                h_xy(point_index) = dxy;
                h_xz(point_index) = dxz;
                h_yy(point_index) = dyy;
                h_yz(point_index) = dyz;
                h_zz(point_index) = dzz;
            }
        }

        struct AOShellGroup
        {
            const HartreeFock::Shell *shell = nullptr;
            Eigen::Vector3d center = Eigen::Vector3d::Zero();
            int first_ao = 0;
            int count = 0;
            double r_max = 0.0; // conservative radial extent for screening
        };

        inline double shell_conservative_extent(
            const HartreeFock::Basis &basis,
            int first_ao,
            int count,
            double tolerance)
        {
            if (tolerance <= 0.0 || count <= 0)
                return std::numeric_limits<double>::infinity();
            const auto &bf0 = basis._basis_functions[static_cast<std::size_t>(first_ao)];
            const auto exps = bf0.exponents();
            const auto coeffs = bf0.coefficients();
            const auto norms = bf0.normalizations();
            int L = bf0._cartesian.x() + bf0._cartesian.y() + bf0._cartesian.z();
            double c_max = 0.0;
            for (int k = 0; k < count; ++k)
                c_max = std::max(c_max, std::abs(basis._basis_functions[static_cast<std::size_t>(first_ao + k)]._component_norm));
            double alpha_min = std::numeric_limits<double>::infinity();
            for (std::size_t p = 0; p < exps.size(); ++p)
                if (exps[p] > 0.0)
                    alpha_min = std::min(alpha_min, exps[p]);
            if (!std::isfinite(alpha_min) || alpha_min <= 0.0)
                return std::numeric_limits<double>::infinity();

            // Upper bound on max(|phi|, |dphi/dx|, |dphi/dy|, |dphi/dz|) at radius r.
            const auto bound = [&](double r) -> double
            {
                const double r2 = r * r;
                const double r_l = ao_integer_power(r, L);
                const double r_lm1 = (L > 0) ? ao_integer_power(r, L - 1) : 0.0;
                const double r_lp1 = r_l * r;
                double s_val = 0.0, s_grad = 0.0;
                for (std::size_t p = 0; p < exps.size(); ++p)
                {
                    const double a = exps[p];
                    const double w = c_max * std::abs(coeffs[p] * norms[p]) * std::exp(-a * r2);
                    s_val += w * r_l;
                    s_grad += w * (static_cast<double>(L) * r_lm1 + 2.0 * a * r_lp1);
                }
                return std::max(s_val, s_grad);
            };

            const double target = 0.01 * tolerance;
            // Peak of r^(L+1) * exp(-alpha_min * r^2) is at sqrt((L+1)/(2*alpha_min)).
            double r_peak = std::sqrt(static_cast<double>(L + 1) / (2.0 * alpha_min));
            double r_hi = std::max(r_peak + 1.0, 2.0);
            while (bound(r_hi) > target && r_hi < 1e4)
                r_hi *= 1.5;
            if (r_hi >= 1e4)
                return std::numeric_limits<double>::infinity();
            double r_lo = r_peak;
            for (int it = 0; it < 20; ++it)
            {
                const double mid = 0.5 * (r_lo + r_hi);
                if (bound(mid) > target)
                    r_lo = mid;
                else
                    r_hi = mid;
            }
            return r_hi;
        }

        inline std::vector<AOShellGroup> build_ao_shell_groups(
            const HartreeFock::Basis &basis,
            double tolerance = 0.0)
        {
            std::vector<AOShellGroup> groups;
            const int nb = static_cast<int>(basis.nbasis());
            int mu = 0;
            while (mu < nb)
            {
                const HartreeFock::Shell *sh = basis._basis_functions[static_cast<std::size_t>(mu)]._shell;
                int end = mu + 1;
                while (end < nb && basis._basis_functions[static_cast<std::size_t>(end)]._shell == sh)
                    ++end;
                AOShellGroup g;
                g.shell = sh;
                g.center = basis._basis_functions[static_cast<std::size_t>(mu)].center();
                g.first_ao = mu;
                g.count = end - mu;
                g.r_max = shell_conservative_extent(basis, mu, g.count, tolerance);
                groups.push_back(g);
                mu = end;
            }
            return groups;
        }

        // Evaluate all Cartesian components of one shell on a block of grid
        // points, computing exp(-alpha * r^2) radial contractions S0, S1 once
        // per shell instead of once per Cartesian component.
        inline void evaluate_shell_group_on_grid(
            const HartreeFock::Basis &basis,
            const AOShellGroup &group,
            const Eigen::Ref<const Eigen::MatrixXd> &grid_points,
            Eigen::MatrixXd &vals,
            Eigen::MatrixXd &gx,
            Eigen::MatrixXd &gy,
            Eigen::MatrixXd &gz)
        {
            const Eigen::Index npts = grid_points.rows();
            const int nc = group.count;
            vals.resize(npts, nc);
            gx.resize(npts, nc);
            gy.resize(npts, nc);
            gz.resize(npts, nc);

            const auto &bf0 = basis._basis_functions[static_cast<std::size_t>(group.first_ao)];
            const double cx = group.center.x(), cy = group.center.y(), cz = group.center.z();
            const auto exponents = bf0.exponents();
            const auto coefficients = bf0.coefficients();
            const auto normalizations = bf0.normalizations();
            const std::size_t nprim = exponents.size();

            // Precompute c_p * N_p once per shell.
            double cn_prim[64];
            std::vector<double> cn_heap;
            double *cn_ptr = cn_prim;
            if (nprim > 64)
            {
                cn_heap.resize(nprim);
                cn_ptr = cn_heap.data();
            }
            for (std::size_t p = 0; p < nprim; ++p)
                cn_ptr[p] = coefficients[p] * normalizations[p];

            int lx[32], ly[32], lz[32];
            double cnorm[32];
            std::vector<int> lx_h, ly_h, lz_h;
            std::vector<double> cn_h;
            int *lx_p = lx, *ly_p = ly, *lz_p = lz;
            double *cnorm_p = cnorm;
            if (nc > 32)
            {
                lx_h.resize(static_cast<std::size_t>(nc));
                ly_h.resize(static_cast<std::size_t>(nc));
                lz_h.resize(static_cast<std::size_t>(nc));
                cn_h.resize(static_cast<std::size_t>(nc));
                lx_p = lx_h.data();
                ly_p = ly_h.data();
                lz_p = lz_h.data();
                cnorm_p = cn_h.data();
            }
            int max_l = 0;
            for (int k = 0; k < nc; ++k)
            {
                const auto &bf = basis._basis_functions[static_cast<std::size_t>(group.first_ao + k)];
                lx_p[k] = bf._cartesian.x();
                ly_p[k] = bf._cartesian.y();
                lz_p[k] = bf._cartesian.z();
                cnorm_p[k] = bf._component_norm;
                max_l = std::max({max_l, lx_p[k], ly_p[k], lz_p[k]});
            }

            // Vectorized SIMD radial contractions S0, S1 across all npts points.
            const Eigen::ArrayXd dx_a = grid_points.col(0).array() - cx;
            const Eigen::ArrayXd dy_a = grid_points.col(1).array() - cy;
            const Eigen::ArrayXd dz_a = grid_points.col(2).array() - cz;
            const Eigen::ArrayXd r2_a = dx_a.square() + dy_a.square() + dz_a.square();
            Eigen::ArrayXd s0_a = Eigen::ArrayXd::Zero(npts);
            Eigen::ArrayXd s1_a = Eigen::ArrayXd::Zero(npts);
            Eigen::ArrayXd g_a(npts);
            for (std::size_t p = 0; p < nprim; ++p)
            {
                const double alpha = exponents[p];
                g_a = cn_ptr[p] * (-alpha * r2_a).exp();
                s0_a += g_a;
                s1_a -= (2.0 * alpha) * g_a;
            }

            double xp[16], yp[16], zp[16];
            for (Eigen::Index pt = 0; pt < npts; ++pt)
            {
                const double dx = dx_a(pt);
                const double dy = dy_a(pt);
                const double dz = dz_a(pt);
                const double s0 = s0_a(pt);
                const double s1 = s1_a(pt);

                xp[0] = 1.0;
                yp[0] = 1.0;
                zp[0] = 1.0;
                for (int l = 1; l <= max_l + 1; ++l)
                {
                    xp[l] = xp[l - 1] * dx;
                    yp[l] = yp[l - 1] * dy;
                    zp[l] = zp[l - 1] * dz;
                }

                for (int k = 0; k < nc; ++k)
                {
                    const int ix = lx_p[k], iy = ly_p[k], iz = lz_p[k];
                    const double w = cnorm_p[k];
                    const double xl = xp[ix], yl = yp[iy], zl = zp[iz];
                    const double yz = yl * zl;
                    const double xz = xl * zl;
                    const double xy = xl * yl;
                    const double s0w = w * s0;
                    const double s1w = w * s1;

                    vals(pt, k) = s0w * xl * yz;
                    gx(pt, k) = (ix > 0 ? static_cast<double>(ix) * xp[ix - 1] * yz * s0w : 0.0) + xp[ix + 1] * yz * s1w;
                    gy(pt, k) = (iy > 0 ? static_cast<double>(iy) * yp[iy - 1] * xz * s0w : 0.0) + yp[iy + 1] * xz * s1w;
                    gz(pt, k) = (iz > 0 ? static_cast<double>(iz) * zp[iz - 1] * xy * s0w : 0.0) + zp[iz + 1] * xy * s1w;
                }
            }
        }

    } // namespace detail

    // Grid points are processed in fixed blocks of kAOBlock consecutive
    // points, aligned at point 0. The block is the unit of AO screening and of
    // every blocked XC contraction (density, XC matrix, XC gradient).
    constexpr Eigen::Index kAOBlock = 128;

    // An AO column is kept in a block when its value or any first derivative
    // exceeds this anywhere in the block (docs/DFT_DEFAULT_GRID.md, S7).
    constexpr double kAOScreenTolerance = 1e-12;

    // One block's AO values and gradients. cols == nullptr means every AO, in
    // order; otherwise column j of phi/g* is AO (*cols)[j] (sorted), and all
    // other AOs are negligible on this block.
    struct AOBlockView
    {
        Eigen::Index p0;
        Eigen::Index n;
        const std::vector<int> *cols;
        Eigen::Ref<const Eigen::MatrixXd> phi;
        std::array<Eigen::Ref<const Eigen::MatrixXd>, 3> grad;

        [[nodiscard]] Eigen::Index ncols() const noexcept { return phi.cols(); }
    };

    inline Eigen::Index ao_block_count(Eigen::Index npoints) noexcept
    {
        return (npoints + kAOBlock - 1) / kAOBlock;
    }

    // Bins of contiguous point blocks for a fixed-order reduction: as many as
    // a 256 MB budget for the per-bin partials allows, at least 8 and at most
    // 64, never more than the blocks. The count never depends on the thread
    // count, so a sum in bin order is identical at any number of threads.
    inline Eigen::Index fixed_bin_count(double bytes_per_bin, Eigen::Index nblocks) noexcept
    {
        constexpr Eigen::Index max_bins = 64;
        constexpr double budget_bytes = 256.0e6;
        const auto cap = static_cast<Eigen::Index>(budget_bytes / std::max(bytes_per_bin, 1.0));
        return std::max<Eigen::Index>(1, std::min({max_bins, std::max<Eigen::Index>(cap, 8), nblocks}));
    }

    struct AOGridEvaluation
    {
        Eigen::MatrixXd values; // [npoints x nbasis] AO values phi_mu(r_p)
        Eigen::MatrixXd grad_x; // [npoints x nbasis] d(phi_mu)/dx at grid points
        Eigen::MatrixXd grad_y; // [npoints x nbasis] d(phi_mu)/dy at grid points
        Eigen::MatrixXd grad_z; // [npoints x nbasis] d(phi_mu)/dz at grid points

        [[nodiscard]] Eigen::Index npoints() const noexcept
        {
            return values.rows();
        }

        [[nodiscard]] Eigen::Index nbasis() const noexcept
        {
            return values.cols();
        }

        [[nodiscard]] Eigen::Index nblocks() const noexcept { return ao_block_count(npoints()); }

        [[nodiscard]] AOBlockView block(Eigen::Index b) const
        {
            const Eigen::Index p0 = b * kAOBlock;
            const Eigen::Index n = std::min(kAOBlock, npoints() - p0);
            return {p0, n, nullptr, values.middleRows(p0, n),
                    {grad_x.middleRows(p0, n), grad_y.middleRows(p0, n), grad_z.middleRows(p0, n)}};
        }

        [[nodiscard]] std::expected<std::reference_wrapper<const Eigen::MatrixXd>, std::string> gradient(int axis) const
        {
            switch (axis)
            {
            case 0:
                return std::cref(grad_x);
            case 1:
                return std::cref(grad_y);
            case 2:
                return std::cref(grad_z);
            default:
                return std::unexpected("AOGridEvaluation::gradient axis must be 0, 1, or 2");
            }
        }
    };

    // AO values and gradients stored per kAOBlock-point block, keeping only
    // the AO columns that are significant on that block. On extended systems
    // most AOs vanish on most blocks (water12: ~27 % kept), which cuts the
    // stored arrays and the blocked XC GEMMs.
    struct ScreenedAOGrid
    {
        Eigen::Index npts = 0;
        Eigen::Index nb = 0;
        std::vector<std::vector<int>> cols; // per block, sorted AO indices
        // One allocation: block b holds phi, d/dx, d/dy, d/dz (each n x k,
        // column-major) back to back from offset[b].
        std::vector<double> buffer;
        std::vector<std::size_t> offset;

        [[nodiscard]] Eigen::Index npoints() const noexcept { return npts; }
        [[nodiscard]] Eigen::Index nbasis() const noexcept { return nb; }
        [[nodiscard]] Eigen::Index nblocks() const noexcept { return static_cast<Eigen::Index>(cols.size()); }
        [[nodiscard]] Eigen::Index block_rows(Eigen::Index b) const noexcept
        {
            return std::min(kAOBlock, npts - b * kAOBlock);
        }

        [[nodiscard]] AOBlockView block(Eigen::Index b) const
        {
            const auto &c = cols[static_cast<std::size_t>(b)];
            const Eigen::Index n = block_rows(b);
            const Eigen::Index k = static_cast<Eigen::Index>(c.size());
            const double *d = buffer.data() + offset[static_cast<std::size_t>(b)];
            using CMap = Eigen::Map<const Eigen::MatrixXd>;
            return {b * kAOBlock, n, &c, CMap(d, n, k), {CMap(d + n * k, n, k), CMap(d + 2 * n * k, n, k), CMap(d + 3 * n * k, n, k)}};
        }

        // Number of stored (point, AO) entries, for reporting.
        [[nodiscard]] Eigen::Index stored_entries() const noexcept
        {
            return static_cast<Eigen::Index>(buffer.size() / 4);
        }
    };

    struct AOGridHessian
    {
        Eigen::MatrixXd h_xx;
        Eigen::MatrixXd h_xy;
        Eigen::MatrixXd h_xz;
        Eigen::MatrixXd h_yy;
        Eigen::MatrixXd h_yz;
        Eigen::MatrixXd h_zz;

        [[nodiscard]] Eigen::Index npoints() const noexcept
        {
            return h_xx.rows();
        }
        [[nodiscard]] Eigen::Index nbasis() const noexcept
        {
            return h_xx.cols();
        }
    };

    // Third derivatives of every AO on the grid (the GGA nuclear Hessian,
    // docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step 2.3). d[c] holds component c of
    // kThirdDerivativeAxes, [npoints x nbasis].
    inline constexpr int kThirdDerivativeAxes[10][3] = {
        {0, 0, 0}, {0, 0, 1}, {0, 0, 2}, {0, 1, 1}, {0, 1, 2}, {0, 2, 2}, {1, 1, 1}, {1, 1, 2}, {1, 2, 2}, {2, 2, 2}};
    struct AOGridThird
    {
        std::array<Eigen::MatrixXd, 10> d;
        // Component index of ∂_a ∂_b ∂_c, any order.
        [[nodiscard]] static int index(int a, int b, int c) noexcept
        {
            int n[3] = {0, 0, 0};
            ++n[a];
            ++n[b];
            ++n[c];
            for (int i = 0; i < 10; ++i)
            {
                int m[3] = {0, 0, 0};
                for (int k = 0; k < 3; ++k)
                    ++m[kThirdDerivativeAxes[i][k]];
                if (m[0] == n[0] && m[1] == n[1] && m[2] == n[2])
                    return i;
            }
            return -1;
        }
        [[nodiscard]] const Eigen::MatrixXd &at(int a, int b, int c) const { return d[static_cast<std::size_t>(index(a, b, c))]; }
    };

    namespace detail
    {
        // D^k of g_l(t) = t^l e^{-α t²} for k = 0..3, from g_l' = l g_{l-1} − 2α g_{l+1}:
        // a Cartesian Gaussian factors into three such functions, so every
        // mixed derivative is a product of 1-D ones.
        inline std::array<double, 4> gaussian_1d_derivatives(double t, int l, double alpha)
        {
            const double e = std::exp(-alpha * t * t);
            // g[j] = t^(l-3+j) e for j = 0..6 (zero below t^0).
            std::array<double, 7> g{};
            for (int j = 0; j < 7; ++j)
            {
                const int pw = l - 3 + j;
                g[static_cast<std::size_t>(j)] = pw < 0 ? 0.0 : ao_integer_power(t, pw) * e;
            }
            std::array<double, 4> out{};
            out[0] = g[3];
            for (int k = 1; k <= 3; ++k)
            {
                std::array<double, 7> next{};
                for (int j = 0; j < 7; ++j)
                {
                    const int pw = l - 3 + j;
                    const double lower = (j > 0 && pw > 0) ? pw * g[static_cast<std::size_t>(j - 1)] : 0.0;
                    const double upper = j < 6 ? g[static_cast<std::size_t>(j + 1)] : 0.0;
                    next[static_cast<std::size_t>(j)] = pw < 0 ? 0.0 : lower - 2.0 * alpha * upper;
                }
                g = next;
                out[static_cast<std::size_t>(k)] = g[3];
            }
            return out;
        }
    } // namespace detail

    // cols != nullptr: only those AOs, column j = AO (*cols)[j].
    // ponytail: dense [npoints x nbasis] × 10; evaluate per point block if a
    // large molecule needs the memory.
    inline std::expected<AOGridThird, std::string>
    evaluate_ao_third_derivatives_on_grid(
        const HartreeFock::Basis &basis,
        const MolecularGrid &molecular_grid,
        const std::vector<int> *cols = nullptr)
    {
        if (molecular_grid.points.cols() != 4)
            return std::unexpected("AO third-derivative evaluation requires molecular grid points with 4 columns");
        const Eigen::Index npoints = molecular_grid.points.rows();
        const Eigen::Index nbasis = cols ? static_cast<Eigen::Index>(cols->size())
                                         : static_cast<Eigen::Index>(basis.nbasis());
        AOGridThird T;
        for (auto &m : T.d)
            m = Eigen::MatrixXd::Zero(npoints, nbasis);
        for (const auto &bf : basis._basis_functions)
            if (bf._shell == nullptr)
                return std::unexpected("AO third-derivative evaluation encountered a basis function with a null shell");
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
        for (Eigen::Index j = 0; j < nbasis; ++j)
        {
            const auto &bf = basis._basis_functions[static_cast<std::size_t>(cols ? (*cols)[static_cast<std::size_t>(j)] : j)];
            const Eigen::Vector3d c = bf.center();
            const int l[3] = {bf._cartesian.x(), bf._cartesian.y(), bf._cartesian.z()};
            const auto ex = bf.exponents();
            const auto co = bf.coefficients();
            const auto no = bf.normalizations();
            for (Eigen::Index p = 0; p < npoints; ++p)
            {
                const double r[3] = {molecular_grid.points(p, 0) - c.x(), molecular_grid.points(p, 1) - c.y(),
                                     molecular_grid.points(p, 2) - c.z()};
                double acc[10] = {};
                for (std::size_t k = 0; k < ex.size(); ++k)
                {
                    const double pref = bf._component_norm * co[k] * no[k];
                    std::array<double, 4> D[3];
                    for (int a = 0; a < 3; ++a)
                        D[a] = detail::gaussian_1d_derivatives(r[a], l[a], ex[k]);
                    for (int i = 0; i < 10; ++i)
                    {
                        int n[3] = {0, 0, 0};
                        for (int a = 0; a < 3; ++a)
                            ++n[kThirdDerivativeAxes[i][a]];
                        acc[i] += pref * D[0][static_cast<std::size_t>(n[0])] * D[1][static_cast<std::size_t>(n[1])] *
                                  D[2][static_cast<std::size_t>(n[2])];
                    }
                }
                for (int i = 0; i < 10; ++i)
                    T.d[static_cast<std::size_t>(i)](p, j) = acc[i];
            }
        }
        return T;
    }

    // cols != nullptr: only those AOs, column j = AO (*cols)[j].
    inline std::expected<AOGridHessian, std::string>
    evaluate_ao_hessian_on_grid(
        const HartreeFock::Basis &basis,
        const MolecularGrid &molecular_grid,
        const std::vector<int> *cols = nullptr)
    {
        if (molecular_grid.points.cols() != 4)
            return std::unexpected("AO Hessian evaluation requires molecular grid points with 4 columns");

        const Eigen::Index npoints = molecular_grid.points.rows();
        const Eigen::Index nbasis = cols ? static_cast<Eigen::Index>(cols->size())
                                         : static_cast<Eigen::Index>(basis.nbasis());

        AOGridHessian H;
        H.h_xx.resize(npoints, nbasis);
        H.h_xy.resize(npoints, nbasis);
        H.h_xz.resize(npoints, nbasis);
        H.h_yy.resize(npoints, nbasis);
        H.h_yz.resize(npoints, nbasis);
        H.h_zz.resize(npoints, nbasis);

        if (nbasis == 0 || npoints == 0)
        {
            H.h_xx.setZero();
            H.h_xy.setZero();
            H.h_xz.setZero();
            H.h_yy.setZero();
            H.h_yz.setZero();
            H.h_zz.setZero();
            return H;
        }

        for (const auto &basis_function : basis._basis_functions)
            if (basis_function._shell == nullptr)
                return std::unexpected("AO Hessian evaluation encountered a basis function with a null shell");

        // Columns are disjoint, so this is bitwise at any thread count. Serial
        // when called from inside a caller's parallel region.
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
        for (Eigen::Index basis_index = 0; basis_index < nbasis; ++basis_index)
        {
            const auto &basis_function = basis._basis_functions[static_cast<std::size_t>(
                cols ? (*cols)[static_cast<std::size_t>(basis_index)] : basis_index)];
            detail::evaluate_contracted_gaussian_hessian_on_grid(
                basis_function,
                molecular_grid.points,
                H.h_xx.col(basis_index),
                H.h_xy.col(basis_index),
                H.h_xz.col(basis_index),
                H.h_yy.col(basis_index),
                H.h_yz.col(basis_index),
                H.h_zz.col(basis_index));
        }

        return H;
    }

    inline std::expected<AOGridEvaluation, std::string>
    evaluate_ao_basis_on_grid(
        const HartreeFock::Basis &basis,
        const MolecularGrid &molecular_grid)
    {
        // Point-major storage (rows = grid points, cols = AOs) keeps the later
        // rho/Vxc contractions simple because those routines work one
        // quadrature point at a time.
        if (molecular_grid.points.cols() != 4)
            return std::unexpected("AO grid evaluation requires molecular grid points with 4 columns");

        const Eigen::Index npoints = molecular_grid.points.rows();
        const Eigen::Index nbasis = static_cast<Eigen::Index>(basis.nbasis());

        AOGridEvaluation evaluation;
        evaluation.values.resize(npoints, nbasis);
        evaluation.grad_x.resize(npoints, nbasis);
        evaluation.grad_y.resize(npoints, nbasis);
        evaluation.grad_z.resize(npoints, nbasis);

        if (nbasis == 0 || npoints == 0)
        {
            evaluation.values.setZero();
            evaluation.grad_x.setZero();
            evaluation.grad_y.setZero();
            evaluation.grad_z.setZero();
            return evaluation;
        }

        for (const auto &basis_function : basis._basis_functions)
            if (basis_function._shell == nullptr)
                return std::unexpected("AO grid evaluation encountered a basis function with a null shell");

        // Shell groups are disjoint in columns, so this is bitwise at any
        // thread count while sharing exp(-alpha * r^2) across shell components.
        const auto groups = detail::build_ao_shell_groups(basis, 0.0);
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
        for (std::size_t g = 0; g < groups.size(); ++g)
        {
            Eigen::MatrixXd v, gx, gy, gz;
            detail::evaluate_shell_group_on_grid(basis, groups[g], molecular_grid.points, v, gx, gy, gz);
            const Eigen::Index c0 = groups[g].first_ao;
            const Eigen::Index nc = groups[g].count;
            evaluation.values.middleCols(c0, nc) = v;
            evaluation.grad_x.middleCols(c0, nc) = gx;
            evaluation.grad_y.middleCols(c0, nc) = gy;
            evaluation.grad_z.middleCols(c0, nc) = gz;
        }

        return evaluation;
    }

    // Shell-by-shell screened AO evaluation with conservative bounding-sphere
    // prescreening (exact `m > tolerance` check preserved for all shells
    // within radial extent). Blocks are disjoint, so bitwise at any thread count.
    inline std::expected<ScreenedAOGrid, std::string>
    evaluate_screened_ao_basis_on_grid(
        const HartreeFock::Basis &basis,
        const MolecularGrid &molecular_grid,
        double tolerance = kAOScreenTolerance)
    {
        if (molecular_grid.points.cols() != 4)
            return std::unexpected("AO grid evaluation requires molecular grid points with 4 columns");
        for (const auto &basis_function : basis._basis_functions)
            if (basis_function._shell == nullptr)
                return std::unexpected("AO grid evaluation encountered a basis function with a null shell");

        ScreenedAOGrid S;
        S.npts = molecular_grid.points.rows();
        S.nb = static_cast<Eigen::Index>(basis.nbasis());
        const Eigen::Index nblocks = ao_block_count(S.npts);
        S.cols.resize(static_cast<std::size_t>(nblocks));
        const auto groups = detail::build_ao_shell_groups(basis, tolerance);

        struct BlockScratch
        {
            std::vector<double> v, gx, gy, gz;
        };
        std::vector<BlockScratch> blk_scratch(static_cast<std::size_t>(nblocks));

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
        for (Eigen::Index b = 0; b < nblocks; ++b)
        {
            const Eigen::Index n = S.block_rows(b);
            const auto points = molecular_grid.points.middleRows(b * kAOBlock, n);

            // Compute block bounding sphere for conservative shell prescreening.
            Eigen::Vector3d bmin = points.leftCols<3>().colwise().minCoeff();
            Eigen::Vector3d bmax = points.leftCols<3>().colwise().maxCoeff();
            const Eigen::Vector3d bcenter = 0.5 * (bmin + bmax);
            const double bradius = 0.5 * (bmax - bmin).norm();

            Eigen::MatrixXd sv, sgx, sgy, sgz;
            auto &keep = S.cols[static_cast<std::size_t>(b)];
            auto &bs = blk_scratch[static_cast<std::size_t>(b)];
            for (const auto &grp : groups)
            {
                if (std::isfinite(grp.r_max))
                {
                    const double dist = (grp.center - bcenter).norm();
                    if (dist - bradius > grp.r_max)
                        continue;
                }
                detail::evaluate_shell_group_on_grid(basis, grp, points, sv, sgx, sgy, sgz);
                for (int k = 0; k < grp.count; ++k)
                {
                    const double m = std::max({sv.col(k).cwiseAbs().maxCoeff(),
                                               sgx.col(k).cwiseAbs().maxCoeff(),
                                               sgy.col(k).cwiseAbs().maxCoeff(),
                                               sgz.col(k).cwiseAbs().maxCoeff()});
                    if (m > tolerance)
                    {
                        keep.push_back(grp.first_ao + k);
                        bs.v.insert(bs.v.end(), sv.col(k).data(), sv.col(k).data() + n);
                        bs.gx.insert(bs.gx.end(), sgx.col(k).data(), sgx.col(k).data() + n);
                        bs.gy.insert(bs.gy.end(), sgy.col(k).data(), sgy.col(k).data() + n);
                        bs.gz.insert(bs.gz.end(), sgz.col(k).data(), sgz.col(k).data() + n);
                    }
                }
            }
        }

        S.offset.resize(static_cast<std::size_t>(nblocks));
        std::size_t total = 0;
        for (Eigen::Index b = 0; b < nblocks; ++b)
        {
            S.offset[static_cast<std::size_t>(b)] = total;
            total += 4 * static_cast<std::size_t>(S.block_rows(b)) * S.cols[static_cast<std::size_t>(b)].size();
        }
        S.buffer.resize(total);

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
        for (Eigen::Index b = 0; b < nblocks; ++b)
        {
            const std::size_t nk = static_cast<std::size_t>(S.block_rows(b)) * S.cols[static_cast<std::size_t>(b)].size();
            if (nk == 0)
                continue;
            const auto &bs = blk_scratch[static_cast<std::size_t>(b)];
            double *d = S.buffer.data() + S.offset[static_cast<std::size_t>(b)];
            std::copy(bs.v.begin(), bs.v.end(), d);
            std::copy(bs.gx.begin(), bs.gx.end(), d + nk);
            std::copy(bs.gy.begin(), bs.gy.end(), d + 2 * nk);
            std::copy(bs.gz.begin(), bs.gz.end(), d + 3 * nk);
        }
        return S;
    }

    // Dense arrays as blocks with every AO kept (no screening), for tests and
    // callers that hold dense arrays: a blocked consumer then sees exactly
    // the AOs, and the products, it saw from the dense arrays.
    inline ScreenedAOGrid as_blocks(const AOGridEvaluation &E)
    {
        ScreenedAOGrid S;
        S.npts = E.npoints();
        S.nb = E.nbasis();
        const Eigen::Index nblocks = ao_block_count(S.npts);
        std::vector<int> all(static_cast<std::size_t>(S.nb));
        for (Eigen::Index mu = 0; mu < S.nb; ++mu)
            all[static_cast<std::size_t>(mu)] = static_cast<int>(mu);
        S.cols.assign(static_cast<std::size_t>(nblocks), all);
        S.offset.resize(static_cast<std::size_t>(nblocks));
        S.buffer.resize(4 * static_cast<std::size_t>(S.npts) * static_cast<std::size_t>(S.nb));
        const Eigen::MatrixXd *in[4] = {&E.values, &E.grad_x, &E.grad_y, &E.grad_z};
        std::size_t offset = 0;
        for (Eigen::Index b = 0; b < nblocks; ++b)
        {
            const Eigen::Index n = S.block_rows(b);
            S.offset[static_cast<std::size_t>(b)] = offset;
            for (int k = 0; k < 4; ++k)
            {
                Eigen::Map<Eigen::MatrixXd>(S.buffer.data() + offset, n, S.nb) = in[k]->middleRows(b * kAOBlock, n);
                offset += static_cast<std::size_t>(n) * static_cast<std::size_t>(S.nb);
            }
        }
        return S;
    }

    // Block b of a screened grid as dense arrays over that block's points:
    // n x nb, screened-out AOs zero (the rows to_dense gives).
    inline AOGridEvaluation dense_block(const ScreenedAOGrid &S, Eigen::Index b)
    {
        const AOBlockView blk = S.block(b);
        AOGridEvaluation E;
        Eigen::MatrixXd *out[4] = {&E.values, &E.grad_x, &E.grad_y, &E.grad_z};
        for (int k = 0; k < 4; ++k)
        {
            *out[k] = Eigen::MatrixXd::Zero(blk.n, S.nb);
            (*out[k])(Eigen::all, *blk.cols) = k == 0 ? blk.phi : blk.grad[static_cast<std::size_t>(k - 1)];
        }
        return E;
    }

    // Sums body(p0, ao, hessian, partial) over the blocks of a screened AO
    // grid. ao is the block as dense arrays over its points (dense_block,
    // local row = point - p0); hessian is its AO Hessian when hessian_basis is
    // set, else null. No array spans the whole grid, so memory is
    // O(block x nbasis). Blocks run in parallel, each into its own rows x cols
    // partial, added in block order: the result does not depend on the thread
    // count. The first failing block, in block order, gives the error.
    template <class Body>
    std::expected<Eigen::MatrixXd, std::string> sum_dense_ao_blocks(
        const ScreenedAOGrid &S, const MolecularGrid &grid, const HartreeFock::Basis *hessian_basis,
        Eigen::Index rows, Eigen::Index cols, Body &&body)
    {
        const Eigen::Index nblocks = S.nblocks();
        if (grid.points.rows() != S.npoints() || grid.points.cols() != 4 ||
            (hessian_basis != nullptr && static_cast<Eigen::Index>(hessian_basis->nbasis()) != S.nbasis()))
            return std::unexpected("AO block sum: grid, AO blocks and basis disagree.");
        std::vector<Eigen::MatrixXd> partial(static_cast<std::size_t>(nblocks));
        std::vector<std::string> error(static_cast<std::size_t>(nblocks));
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
        for (Eigen::Index b = 0; b < nblocks; ++b)
        {
            auto &part = partial[static_cast<std::size_t>(b)];
            part = Eigen::MatrixXd::Zero(rows, cols);
            const AOGridEvaluation ao = dense_block(S, b);
            std::optional<AOGridHessian> hessian;
            if (hessian_basis != nullptr)
            {
                MolecularGrid block_grid;
                block_grid.points = grid.points.middleRows(b * kAOBlock, ao.npoints());
                auto h = evaluate_ao_hessian_on_grid(*hessian_basis, block_grid);
                if (!h)
                {
                    error[static_cast<std::size_t>(b)] = h.error();
                    continue;
                }
                hessian = std::move(*h);
            }
            const std::expected<void, std::string> done =
                body(b * kAOBlock, ao, hessian ? &*hessian : nullptr, part);
            if (!done)
                error[static_cast<std::size_t>(b)] = done.error();
        }
        Eigen::MatrixXd total = Eigen::MatrixXd::Zero(rows, cols);
        for (Eigen::Index b = 0; b < nblocks; ++b)
        {
            if (!error[static_cast<std::size_t>(b)].empty())
                return std::unexpected(error[static_cast<std::size_t>(b)]);
            total += partial[static_cast<std::size_t>(b)];
        }
        return total;
    }

    // The whole grid as dense arrays, for tests that compare screened and
    // dense consumers; no production path holds one. Screened-out entries
    // are zero, so they see the same AOs as the blocked SCF.
    inline AOGridEvaluation to_dense(const ScreenedAOGrid &S)
    {
        AOGridEvaluation E;
        E.values = Eigen::MatrixXd::Zero(S.npts, S.nb);
        E.grad_x = Eigen::MatrixXd::Zero(S.npts, S.nb);
        E.grad_y = Eigen::MatrixXd::Zero(S.npts, S.nb);
        E.grad_z = Eigen::MatrixXd::Zero(S.npts, S.nb);
        Eigen::MatrixXd *out[4] = {&E.values, &E.grad_x, &E.grad_y, &E.grad_z};
        for (Eigen::Index b = 0; b < S.nblocks(); ++b)
        {
            const AOBlockView blk = S.block(b);
            out[0]->middleRows(blk.p0, blk.n)(Eigen::all, *blk.cols) = blk.phi;
            for (int k = 0; k < 3; ++k)
                out[k + 1]->middleRows(blk.p0, blk.n)(Eigen::all, *blk.cols) = blk.grad[k];
        }
        return E;
    }

} // namespace DFT

#endif // DFT_AO_GRID_H
