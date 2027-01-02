#include "xc_grid.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace DFT
{

    namespace
    {

        std::expected<void, std::string> validate_ao_grid(const AOGridEvaluation &ao_grid)
        {
            const Eigen::Index npoints = ao_grid.values.rows();
            const Eigen::Index nbasis = ao_grid.values.cols();

            if (npoints < 0 || nbasis < 0)
                return std::unexpected("AO grid dimensions must be non-negative");

            if (ao_grid.grad_x.rows() != npoints || ao_grid.grad_y.rows() != npoints || ao_grid.grad_z.rows() != npoints)
                return std::unexpected("AO grid gradient arrays must match the value-grid point count");

            if (ao_grid.grad_x.cols() != nbasis || ao_grid.grad_y.cols() != nbasis || ao_grid.grad_z.cols() != nbasis)
                return std::unexpected("AO grid gradient arrays must match the value-grid basis count");

            return {};
        }

        std::expected<void, std::string> validate_density_matrix(
            const Eigen::Ref<const Eigen::MatrixXd> &density,
            Eigen::Index nbasis,
            const std::string &label)
        {
            if (density.rows() != nbasis || density.cols() != nbasis)
                return std::unexpected(
                    label + " density matrix must be " +
                    std::to_string(nbasis) + "x" + std::to_string(nbasis));

            return {};
        }

        std::expected<void, std::string> validate_ao_grid(const ScreenedAOGrid &ao_grid)
        {
            if (ao_grid.nblocks() != ao_block_count(ao_grid.npoints()) ||
                ao_grid.offset.size() != ao_grid.cols.size())
                return std::unexpected("screened AO grid block count does not match its point count");
            return {};
        }

        template <class AOGrid>
        DensityChannelOnGrid evaluate_density_channel(
            const AOGrid &ao_grid,
            const Eigen::Ref<const Eigen::MatrixXd> &density,
            Eigen::Index slice_begin = 0,
            Eigen::Index slice_end = -1,
            bool with_tau = false)
        {
            // The density matrix is symmetrized defensively before grid
            // contraction so tiny SCF asymmetries do not leak into rho or its
            // gradient.  Within each block below, `density_times_values` is
            // reused across rho and all gradient components to keep the AO-grid
            // contractions compact.
            const Eigen::MatrixXd symmetric_density = 0.5 * (density + density.transpose());

            const Eigen::Index npoints = ao_grid.npoints();

            // MPI slice: compute rho/grad only on [lo, hi); the arrays stay full
            // length npoints with the rest left ZERO. Downstream (libxc pack,
            // matrix assembly) indexes by absolute point, so full-length arrays
            // are required; zero rho outside the slice contributes zero XC there,
            // and the driver's MPI_SUM over disjoint slices reassembles the whole.
            // slice_end < 0 = all points (serial default) => byte-identical.
            const Eigen::Index lo = (slice_end < 0) ? 0 : slice_begin;
            const Eigen::Index hi = (slice_end < 0) ? npoints : slice_end;

            DensityChannelOnGrid channel;
            channel.rho = Eigen::VectorXd::Zero(npoints);
            channel.grad_x = Eigen::VectorXd::Zero(npoints);
            channel.grad_y = Eigen::VectorXd::Zero(npoints);
            channel.grad_z = Eigen::VectorXd::Zero(npoints);
            if (with_tau)
                channel.tau = Eigen::VectorXd::Zero(npoints);

            // Over AO blocks: each block writes only its own rows, so there is
            // no cross-thread summation and no dependence on completion order.
            // That matters here -- the historical DFT jitter came from an
            // order-dependent reduction in the XC matrix build, and this loop
            // deliberately has none.  A screened block contracts only its kept
            // AOs with the matching density sub-block P(s, s).
            //
            // Eigen's own GEMM threading stays disabled (EIGEN_DONT_PARALLELIZE);
            // each block is a serial Eigen product called from one OpenMP thread,
            // so this does not nest a second thread pool against ours.
            const Eigen::Index b_lo = lo / kAOBlock;
            const Eigen::Index b_hi = ao_block_count(hi);

#ifdef USE_OPENMP
            // Degrade to serial if a caller ever wraps this in its own region,
            // rather than oversubscribing the cores.
#pragma omp parallel if (!omp_in_parallel())
#endif
            {
                Eigen::MatrixXd P_sub;
                Eigen::MatrixXd density_times_values;
                Eigen::MatrixXd grad_times_density;
#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (Eigen::Index b = b_lo; b < b_hi; ++b)
                {
                    const AOBlockView blk = ao_grid.block(b);
                    const Eigen::Index nc = blk.ncols();
                    if (nc == 0)
                        continue;
                    const Eigen::Index r0 = std::max(lo, blk.p0) - blk.p0;
                    const Eigen::Index rows = std::min(hi, blk.p0 + blk.n) - blk.p0 - r0;
                    if (rows <= 0)
                        continue;
                    const Eigen::Index start = blk.p0 + r0;

                    if (blk.cols)
                        P_sub = symmetric_density(*blk.cols, *blk.cols);
                    const Eigen::MatrixXd &P = blk.cols ? P_sub : symmetric_density;

                    const auto values_block = blk.phi.middleRows(r0, rows);
                    density_times_values.resize(rows, nc);
                    density_times_values.noalias() = values_block * P;

                    channel.rho.segment(start, rows) =
                        (values_block.array() * density_times_values.array()).rowwise().sum();
                    channel.grad_x.segment(start, rows) =
                        (2.0 * blk.grad[0].middleRows(r0, rows).array() * density_times_values.array()).rowwise().sum();
                    channel.grad_y.segment(start, rows) =
                        (2.0 * blk.grad[1].middleRows(r0, rows).array() * density_times_values.array()).rowwise().sum();
                    channel.grad_z.segment(start, rows) =
                        (2.0 * blk.grad[2].middleRows(r0, rows).array() * density_times_values.array()).rowwise().sum();
                    if (with_tau)
                    {
                        // τ = ½ Σ_k (∇_k φ) P (∇_k φ)ᵀ per point.
                        grad_times_density.resize(rows, nc);
                        for (int k = 0; k < 3; ++k)
                        {
                            const auto grad_block = blk.grad[k].middleRows(r0, rows);
                            grad_times_density.noalias() = grad_block * P;
                            channel.tau.segment(start, rows) +=
                                (0.5 * grad_block.array() * grad_times_density.array()).rowwise().sum().matrix();
                        }
                    }
                }
            }

            return channel;
        }

        std::vector<double> pack_rho(const DensityOnGrid &density)
        {
            const Eigen::Index npoints = density.npoints();
            std::vector<double> rho(static_cast<std::size_t>(npoints * (density.polarized ? 2 : 1)));

            // libxc expects point-major arrays:
            //   unpolarized: [rho(point0), rho(point1), ...]
            //   polarized:   [rho_a(point0), rho_b(point0), rho_a(point1), ...]
            if (!density.polarized)
            {
                for (Eigen::Index point = 0; point < npoints; ++point)
                    rho[static_cast<std::size_t>(point)] = density.total.rho(point);
                return rho;
            }

            for (Eigen::Index point = 0; point < npoints; ++point)
            {
                const std::size_t offset = static_cast<std::size_t>(2 * point);
                rho[offset] = density.alpha.rho(point);
                rho[offset + 1] = density.beta.rho(point);
            }

            return rho;
        }

        // libxc layout: unpolarized [τ(p0), τ(p1), ...]; polarized
        // [τ_a(p0), τ_b(p0), τ_a(p1), ...], as pack_rho.
        std::vector<double> pack_tau(const DensityOnGrid &density)
        {
            const Eigen::Index npoints = density.npoints();
            if (!density.polarized)
                return std::vector<double>(density.total.tau.data(), density.total.tau.data() + npoints);
            std::vector<double> tau(static_cast<std::size_t>(2 * npoints));
            for (Eigen::Index point = 0; point < npoints; ++point)
            {
                tau[static_cast<std::size_t>(2 * point)] = density.alpha.tau(point);
                tau[static_cast<std::size_t>(2 * point + 1)] = density.beta.tau(point);
            }
            return tau;
        }

        std::vector<double> pack_sigma(const DensityOnGrid &density)
        {
            const Eigen::Index npoints = density.npoints();
            std::vector<double> sigma(static_cast<std::size_t>(npoints * (density.polarized ? 3 : 1)));

            if (!density.polarized)
            {
                const Eigen::VectorXd sigma_total = density.total.gradient_squared();
                for (Eigen::Index point = 0; point < npoints; ++point)
                    sigma[static_cast<std::size_t>(point)] = sigma_total(point);
                return sigma;
            }

            const Eigen::VectorXd sigma_aa = density.alpha.gradient_squared();
            const Eigen::VectorXd sigma_bb = density.beta.gradient_squared();
            // libxc's polarized GGA interface uses the conventional ordering
            // (sigma_aa, sigma_ab, sigma_bb) at each grid point rather than a
            // full 2x2 spin-gradient matrix.
            const Eigen::VectorXd sigma_ab =
                (density.alpha.grad_x.array() * density.beta.grad_x.array() + density.alpha.grad_y.array() * density.beta.grad_y.array() + density.alpha.grad_z.array() * density.beta.grad_z.array()).matrix();

            for (Eigen::Index point = 0; point < npoints; ++point)
            {
                const std::size_t offset = static_cast<std::size_t>(3 * point);
                sigma[offset] = sigma_aa(point);
                sigma[offset + 1] = sigma_ab(point);
                sigma[offset + 2] = sigma_bb(point);
            }

            return sigma;
        }

        Eigen::MatrixXd unpack_point_major(
            const std::vector<double> &data,
            Eigen::Index npoints,
            Eigen::Index ncols)
        {
            // libxc returns derivatives in the same point-major layout that its
            // evaluation routines consume.  Convert back to an Eigen matrix with
            // one row per grid point so later AO assembly code can stay vectorized.
            Eigen::MatrixXd matrix(npoints, ncols);
            for (Eigen::Index point = 0; point < npoints; ++point)
            {
                for (Eigen::Index col = 0; col < ncols; ++col)
                {
                    matrix(point, col) = data[static_cast<std::size_t>(point * ncols + col)];
                }
            }
            return matrix;
        }

        std::expected<void, std::string> validate_functional_compatibility(
            const DensityOnGrid &density,
            const XC::Functional &functional,
            const std::string &label)
        {
            const bool functional_polarized = functional.spin() == XC::Spin::Polarized;
            if (functional_polarized != density.polarized)
                return std::unexpected(label + " spin mode does not match the density spin structure");

            if (functional.is_meta_gga_like() && functional.needs_laplacian())
                return std::unexpected(label + " functional " + functional.name() +
                                       " depends on the density Laplacian, which planck-dft does not evaluate "
                                       "(docs/META_GGA_SCOPE.md); only tau-dependent meta-GGAs are supported");
            if (functional.is_meta_gga_like())
            {
                const auto &channel = density.polarized ? density.alpha : density.total;
                if (channel.tau.size() != density.npoints() ||
                    (density.polarized && density.beta.tau.size() != density.npoints()))
                    return std::unexpected(label + " meta-GGA evaluation needs tau on the grid");
            }

            if (!functional.is_supported_semilocal())
            {
                return std::unexpected(
                    label + " functional family is not supported by the current semilocal DFT grid layer");
            }

            return {};
        }

        std::expected<XCFunctionalGridResult, std::string> evaluate_functional_on_grid(
            const MolecularGrid &molecular_grid,
            const DensityOnGrid &density,
            const XC::Functional &functional,
            const std::string &label)
        {
            if (auto compatible = validate_functional_compatibility(density, functional, label); !compatible)
                return std::unexpected(compatible.error());

            if (molecular_grid.points.cols() != 4)
                return std::unexpected(label + " evaluation requires a molecular grid with quadrature weights");

            const Eigen::Index npoints = density.npoints();
            if (molecular_grid.points.rows() != npoints)
                return std::unexpected(label + " evaluation received inconsistent density/grid sizes");

            XCFunctionalGridResult result;
            result.name = functional.name();
            result.family = functional.family();
            result.polarized = density.polarized;
            result.uses_gradients = functional.is_gga_like() || functional.is_meta_gga_like();

            const bool is_lda = functional.is_lda_like();
            const bool is_gga = !is_lda && functional.is_gga_like();
            const bool is_mgga = !is_lda && !is_gga && functional.is_meta_gga_like();
            if (!is_lda && !is_gga && !is_mgga)
                return std::unexpected(label + " evaluation reached an unsupported functional family");

            const int spin_cols = functional.spin_components();
            const int sigma_cols = (is_gga || is_mgga) ? functional.sigma_components() : 0;
            const int tau_cols = is_mgga ? spin_cols : 0;

            result.exc.resize(npoints);
            result.vrho.resize(npoints, spin_cols);
            result.vsigma.resize(npoints, sigma_cols);
            result.vtau.resize(npoints, tau_cols);

            constexpr Eigen::Index kChunk = 1024;
            const Eigen::Index nchunks = (npoints + kChunk - 1) / kChunk;
            std::string first_error;
            bool failed = false;

#ifdef USE_OPENMP
#pragma omp parallel if (nchunks > 1 && !omp_in_parallel())
#endif
            {
                std::vector<double> rho_buf, sigma_buf, tau_buf, exc_buf, vrho_buf, vsigma_buf, vtau_buf;
                rho_buf.reserve(static_cast<std::size_t>(kChunk * spin_cols));
                if (sigma_cols > 0)
                    sigma_buf.reserve(static_cast<std::size_t>(kChunk * sigma_cols));
                if (tau_cols > 0)
                    tau_buf.reserve(static_cast<std::size_t>(kChunk * tau_cols));

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (Eigen::Index c = 0; c < nchunks; ++c)
                {
                    if (failed)
                        continue;
                    const Eigen::Index lo = c * kChunk;
                    const Eigen::Index np = std::min(kChunk, npoints - lo);
                    rho_buf.resize(static_cast<std::size_t>(np * spin_cols));
                    if (!density.polarized)
                    {
                        for (Eigen::Index p = 0; p < np; ++p)
                            rho_buf[static_cast<std::size_t>(p)] = density.total.rho(lo + p);
                    }
                    else
                    {
                        for (Eigen::Index p = 0; p < np; ++p)
                        {
                            rho_buf[static_cast<std::size_t>(2 * p)] = density.alpha.rho(lo + p);
                            rho_buf[static_cast<std::size_t>(2 * p + 1)] = density.beta.rho(lo + p);
                        }
                    }

                    if (sigma_cols > 0)
                    {
                        sigma_buf.resize(static_cast<std::size_t>(np * sigma_cols));
                        if (!density.polarized)
                        {
                            for (Eigen::Index p = 0; p < np; ++p)
                            {
                                const Eigen::Index gp = lo + p;
                                const double gx = density.total.grad_x(gp);
                                const double gy = density.total.grad_y(gp);
                                const double gz = density.total.grad_z(gp);
                                sigma_buf[static_cast<std::size_t>(p)] = gx * gx + gy * gy + gz * gz;
                            }
                        }
                        else
                        {
                            for (Eigen::Index p = 0; p < np; ++p)
                            {
                                const Eigen::Index gp = lo + p;
                                const double ax = density.alpha.grad_x(gp), ay = density.alpha.grad_y(gp), az = density.alpha.grad_z(gp);
                                const double bx = density.beta.grad_x(gp), by = density.beta.grad_y(gp), bz = density.beta.grad_z(gp);
                                const std::size_t off = static_cast<std::size_t>(3 * p);
                                sigma_buf[off] = ax * ax + ay * ay + az * az;
                                sigma_buf[off + 1] = ax * bx + ay * by + az * bz;
                                sigma_buf[off + 2] = bx * bx + by * by + bz * bz;
                            }
                        }
                    }

                    if (tau_cols > 0)
                    {
                        tau_buf.resize(static_cast<std::size_t>(np * tau_cols));
                        if (!density.polarized)
                        {
                            for (Eigen::Index p = 0; p < np; ++p)
                                tau_buf[static_cast<std::size_t>(p)] = density.total.tau(lo + p);
                        }
                        else
                        {
                            for (Eigen::Index p = 0; p < np; ++p)
                            {
                                tau_buf[static_cast<std::size_t>(2 * p)] = density.alpha.tau(lo + p);
                                tau_buf[static_cast<std::size_t>(2 * p + 1)] = density.beta.tau(lo + p);
                            }
                        }
                    }

                    std::expected<void, std::string> eval;
                    if (is_lda)
                        eval = functional.evaluate_lda_exc_vxc(rho_buf, static_cast<int>(np), exc_buf, vrho_buf);
                    else if (is_gga)
                        eval = functional.evaluate_gga_exc_vxc(rho_buf, sigma_buf, static_cast<int>(np), exc_buf, vrho_buf, vsigma_buf);
                    else
                        eval = functional.evaluate_mgga_exc_vxc(rho_buf, sigma_buf, tau_buf, static_cast<int>(np), exc_buf, vrho_buf, vsigma_buf, vtau_buf);

                    if (!eval)
                    {
#ifdef USE_OPENMP
#pragma omp critical
#endif
                        {
                            if (!failed)
                            {
                                failed = true;
                                first_error = label + " evaluation failed: " + eval.error();
                            }
                        }
                        continue;
                    }

                    for (Eigen::Index p = 0; p < np; ++p)
                    {
                        result.exc(lo + p) = exc_buf[static_cast<std::size_t>(p)];
                        for (int col = 0; col < spin_cols; ++col)
                            result.vrho(lo + p, col) = vrho_buf[static_cast<std::size_t>(p * spin_cols + col)];
                        for (int col = 0; col < sigma_cols; ++col)
                            result.vsigma(lo + p, col) = vsigma_buf[static_cast<std::size_t>(p * sigma_cols + col)];
                        for (int col = 0; col < tau_cols; ++col)
                            result.vtau(lo + p, col) = vtau_buf[static_cast<std::size_t>(p * tau_cols + col)];
                    }
                }
            }
            if (failed)
                return std::unexpected(first_error);

            // The XC energy density stored here is the quadrature-ready
            // integrand rho(r) * eps_xc(r).  The actual scalar XC contribution
            // is obtained only after multiplying by the molecular grid weights.
            result.energy_density =
                (density.total.rho.array() * result.exc.array()).matrix();
            result.energy = molecular_grid.points.col(3).dot(result.energy_density);
            return result;
        }

        XCFunctionalGridResult zero_functional_result(
            const DensityOnGrid &density,
            const std::string &name)
        {
            const Eigen::Index npoints = density.npoints();
            const Eigen::Index spin_components = density.polarized ? 2 : 1;

            XCFunctionalGridResult result;
            result.name = name;
            result.family = XC_FAMILY_UNKNOWN;
            result.polarized = density.polarized;
            result.uses_gradients = false;
            result.exc = Eigen::VectorXd::Zero(npoints);
            result.vrho = Eigen::MatrixXd::Zero(npoints, spin_components);
            result.vsigma.resize(npoints, 0);
            result.vtau.resize(npoints, 0);
            result.energy_density = Eigen::VectorXd::Zero(npoints);
            result.energy = 0.0;
            return result;
        }

        Eigen::MatrixXd combine_response(
            Eigen::Index npoints,
            const Eigen::MatrixXd &lhs,
            const Eigen::MatrixXd &rhs)
        {
            const Eigen::Index ncols = std::max(lhs.cols(), rhs.cols());
            Eigen::MatrixXd combined = Eigen::MatrixXd::Zero(npoints, ncols);

            if (lhs.cols() > 0)
                combined.leftCols(lhs.cols()) += lhs;
            if (rhs.cols() > 0)
                combined.leftCols(rhs.cols()) += rhs;

            return combined;
        }

    } // namespace

    Eigen::VectorXd DensityChannelOnGrid::gradient_squared() const
    {
        return (grad_x.array().square() + grad_y.array().square() + grad_z.array().square()).matrix();
    }

    std::expected<double, std::string> DensityChannelOnGrid::integrated_density(const MolecularGrid &molecular_grid) const
    {
        if (molecular_grid.points.cols() != 4)
        {
            return std::unexpected(
                "integrated_density requires a molecular grid with quadrature weights");
        }

        if (molecular_grid.points.rows() != npoints())
        {
            return std::unexpected(
                "integrated_density received inconsistent density/grid sizes");
        }

        return molecular_grid.points.col(3).dot(rho);
    }

    std::expected<double, std::string> DensityOnGrid::integrated_electrons(const MolecularGrid &molecular_grid) const
    {
        return total.integrated_density(molecular_grid);
    }

    namespace
    {
    template <class AOGrid>
    std::expected<DensityOnGrid, std::string>
    density_restricted(
        const AOGrid &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
        Eigen::Index slice_begin,
        Eigen::Index slice_end,
        bool with_tau = false)
    {
        if (auto valid = validate_ao_grid(ao_grid); !valid)
            return std::unexpected(valid.error());

        if (auto valid = validate_density_matrix(restricted_density, ao_grid.nbasis(), "restricted"); !valid)
            return std::unexpected(valid.error());

        DensityOnGrid density;
        density.polarized = false;
        density.total = evaluate_density_channel(ao_grid, restricted_density, slice_begin, slice_end, with_tau);

        density.alpha.rho = 0.5 * density.total.rho;
        density.alpha.grad_x = 0.5 * density.total.grad_x;
        density.alpha.grad_y = 0.5 * density.total.grad_y;
        density.alpha.grad_z = 0.5 * density.total.grad_z;
        if (with_tau)
            density.alpha.tau = 0.5 * density.total.tau;

        density.beta = density.alpha;
        return density;
    }

    template <class AOGrid>
    std::expected<DensityOnGrid, std::string>
    density_unrestricted(
        const AOGrid &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &beta_density,
        Eigen::Index slice_begin,
        Eigen::Index slice_end,
        bool with_tau = false)
    {
        if (auto valid = validate_ao_grid(ao_grid); !valid)
            return std::unexpected(valid.error());

        if (auto valid = validate_density_matrix(alpha_density, ao_grid.nbasis(), "alpha"); !valid)
            return std::unexpected(valid.error());

        if (auto valid = validate_density_matrix(beta_density, ao_grid.nbasis(), "beta"); !valid)
            return std::unexpected(valid.error());

        DensityOnGrid density;
        density.polarized = true;
        density.alpha = evaluate_density_channel(ao_grid, alpha_density, slice_begin, slice_end, with_tau);
        density.beta = evaluate_density_channel(ao_grid, beta_density, slice_begin, slice_end, with_tau);

        density.total.rho = density.alpha.rho + density.beta.rho;
        density.total.grad_x = density.alpha.grad_x + density.beta.grad_x;
        density.total.grad_y = density.alpha.grad_y + density.beta.grad_y;
        density.total.grad_z = density.alpha.grad_z + density.beta.grad_z;
        if (with_tau)
            density.total.tau = density.alpha.tau + density.beta.tau;

        return density;
    }
    } // namespace

    std::expected<DensityOnGrid, std::string>
    evaluate_density_on_grid(const AOGridEvaluation &ao_grid, const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
                             Eigen::Index slice_begin, Eigen::Index slice_end, bool with_tau)
    {
        return density_restricted(ao_grid, restricted_density, slice_begin, slice_end, with_tau);
    }

    std::expected<DensityOnGrid, std::string>
    evaluate_density_on_grid(const ScreenedAOGrid &ao_grid, const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
                             Eigen::Index slice_begin, Eigen::Index slice_end, bool with_tau)
    {
        return density_restricted(ao_grid, restricted_density, slice_begin, slice_end, with_tau);
    }

    std::expected<DensityOnGrid, std::string>
    evaluate_density_on_grid(const AOGridEvaluation &ao_grid, const Eigen::Ref<const Eigen::MatrixXd> &alpha_density,
                             const Eigen::Ref<const Eigen::MatrixXd> &beta_density,
                             Eigen::Index slice_begin, Eigen::Index slice_end, bool with_tau)
    {
        return density_unrestricted(ao_grid, alpha_density, beta_density, slice_begin, slice_end, with_tau);
    }

    std::expected<DensityOnGrid, std::string>
    evaluate_density_on_grid(const ScreenedAOGrid &ao_grid, const Eigen::Ref<const Eigen::MatrixXd> &alpha_density,
                             const Eigen::Ref<const Eigen::MatrixXd> &beta_density,
                             Eigen::Index slice_begin, Eigen::Index slice_end, bool with_tau)
    {
        return density_unrestricted(ao_grid, alpha_density, beta_density, slice_begin, slice_end, with_tau);
    }

    std::expected<XCGridEvaluation, std::string>
    evaluate_xc_on_grid(
        const MolecularGrid &molecular_grid,
        const DensityOnGrid &density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional)
    {
        if (molecular_grid.points.cols() != 4)
            return std::unexpected("XC grid evaluation requires quadrature weights in the fourth molecular-grid column");

        if (molecular_grid.points.rows() != density.npoints())
            return std::unexpected("XC grid evaluation received inconsistent density/grid sizes");

        auto exchange = evaluate_functional_on_grid(
            molecular_grid,
            density,
            exchange_functional,
            "exchange");
        if (!exchange)
            return std::unexpected(exchange.error());

        std::expected<XCFunctionalGridResult, std::string> correlation =
            exchange_functional.is_combined_exchange_correlation()
                ? std::expected<XCFunctionalGridResult, std::string>(
                      zero_functional_result(density, "included in " + exchange->name))
                : evaluate_functional_on_grid(
                      molecular_grid,
                      density,
                      correlation_functional,
                      "correlation");
        if (!correlation)
            return std::unexpected(correlation.error());

        XCGridEvaluation evaluation;
        evaluation.density = density;
        evaluation.exchange = std::move(*exchange);
        evaluation.correlation = std::move(*correlation);

        const Eigen::Index npoints = density.npoints();
        evaluation.exc = evaluation.exchange.exc + evaluation.correlation.exc;
        evaluation.vrho = evaluation.exchange.vrho + evaluation.correlation.vrho;
        evaluation.vsigma = combine_response(
            npoints,
            evaluation.exchange.vsigma,
            evaluation.correlation.vsigma);
        evaluation.vtau = combine_response(npoints, evaluation.exchange.vtau, evaluation.correlation.vtau);
        evaluation.energy_density =
            evaluation.exchange.energy_density + evaluation.correlation.energy_density;

        evaluation.exchange_energy = evaluation.exchange.energy;
        evaluation.correlation_energy = evaluation.correlation.energy;
        evaluation.total_energy = evaluation.exchange_energy + evaluation.correlation_energy;
        evaluation.full_range_exchange_coefficient = exchange_functional.fock_exchange_coefficient();
        evaluation.short_range_exchange_coefficient = exchange_functional.short_range_exchange_coefficient();
        evaluation.range_separation_omega = exchange_functional.range_separation_omega();
        evaluation.exact_exchange_coefficient =
            evaluation.full_range_exchange_coefficient + evaluation.short_range_exchange_coefficient;
        auto integrated_electrons = density.integrated_electrons(molecular_grid);
        if (!integrated_electrons)
            return std::unexpected(integrated_electrons.error());
        evaluation.integrated_electrons = *integrated_electrons;
        return evaluation;
    }

    namespace
    {
    // τ is evaluated only for a meta-GGA (a combined XC functional ignores
    // the correlation slot).
    bool needs_tau(const XC::Functional &exchange, const XC::Functional &correlation)
    {
        return exchange.is_meta_gga_like() ||
               (!exchange.is_combined_exchange_correlation() && correlation.is_meta_gga_like());
    }

    template <class AOGrid>
    std::expected<XCGridEvaluation, std::string>
    xc_restricted(
        const MolecularGrid &molecular_grid,
        const AOGrid &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        Eigen::Index slice_begin,
        Eigen::Index slice_end)
    {
        auto density = density_restricted(ao_grid, restricted_density, slice_begin, slice_end,
                                          needs_tau(exchange_functional, correlation_functional));
        if (!density)
            return std::unexpected(density.error());

        return evaluate_xc_on_grid(
            molecular_grid,
            *density,
            exchange_functional,
            correlation_functional);
    }

    template <class AOGrid>
    std::expected<XCGridEvaluation, std::string>
    xc_unrestricted(
        const MolecularGrid &molecular_grid,
        const AOGrid &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &beta_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        Eigen::Index slice_begin,
        Eigen::Index slice_end)
    {
        auto density = density_unrestricted(ao_grid, alpha_density, beta_density, slice_begin, slice_end,
                                            needs_tau(exchange_functional, correlation_functional));
        if (!density)
            return std::unexpected(density.error());

        return evaluate_xc_on_grid(
            molecular_grid,
            *density,
            exchange_functional,
            correlation_functional);
    }
    } // namespace

    std::expected<XCGridEvaluation, std::string>
    evaluate_xc_on_grid(const MolecularGrid &molecular_grid, const AOGridEvaluation &ao_grid,
                        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
                        const XC::Functional &exchange_functional, const XC::Functional &correlation_functional,
                        Eigen::Index slice_begin, Eigen::Index slice_end)
    {
        return xc_restricted(molecular_grid, ao_grid, restricted_density, exchange_functional,
                             correlation_functional, slice_begin, slice_end);
    }

    std::expected<XCGridEvaluation, std::string>
    evaluate_xc_on_grid(const MolecularGrid &molecular_grid, const ScreenedAOGrid &ao_grid,
                        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
                        const XC::Functional &exchange_functional, const XC::Functional &correlation_functional,
                        Eigen::Index slice_begin, Eigen::Index slice_end)
    {
        return xc_restricted(molecular_grid, ao_grid, restricted_density, exchange_functional,
                             correlation_functional, slice_begin, slice_end);
    }

    std::expected<XCGridEvaluation, std::string>
    evaluate_xc_on_grid(const MolecularGrid &molecular_grid, const AOGridEvaluation &ao_grid,
                        const Eigen::Ref<const Eigen::MatrixXd> &alpha_density,
                        const Eigen::Ref<const Eigen::MatrixXd> &beta_density,
                        const XC::Functional &exchange_functional, const XC::Functional &correlation_functional,
                        Eigen::Index slice_begin, Eigen::Index slice_end)
    {
        return xc_unrestricted(molecular_grid, ao_grid, alpha_density, beta_density, exchange_functional,
                               correlation_functional, slice_begin, slice_end);
    }

    std::expected<XCGridEvaluation, std::string>
    evaluate_xc_on_grid(const MolecularGrid &molecular_grid, const ScreenedAOGrid &ao_grid,
                        const Eigen::Ref<const Eigen::MatrixXd> &alpha_density,
                        const Eigen::Ref<const Eigen::MatrixXd> &beta_density,
                        const XC::Functional &exchange_functional, const XC::Functional &correlation_functional,
                        Eigen::Index slice_begin, Eigen::Index slice_end)
    {
        return xc_unrestricted(molecular_grid, ao_grid, alpha_density, beta_density, exchange_functional,
                               correlation_functional, slice_begin, slice_end);
    }

    std::expected<VV10Evaluation, std::string> evaluate_vv10(
        const MolecularGrid &grid,
        const DensityChannelOnGrid &total,
        double b, double C,
        Eigen::Index outer_begin,
        Eigen::Index outer_end)
    {
        const Eigen::Index n = grid.points.rows();
        if (grid.points.cols() != 4 || total.npoints() != n)
            return std::unexpected("VV10: grid and density point counts disagree");
        if (b <= 0.0)
            return std::unexpected("VV10: invalid b parameter");
        const Eigen::Index lo = outer_end < 0 ? 0 : outer_begin;
        const Eigen::Index hi = outer_end < 0 ? n : outer_end;
        if (lo < 0 || hi > n || lo > hi)
            return std::unexpected("VV10: outer slice out of range");

        constexpr double thresh = 1e-8;
        const double pi = 3.14159265358979323846;
        const double pi43 = 4.0 * pi / 3.0;
        const double kvv = b * 1.5 * pi * std::pow(9.0 * pi, -1.0 / 6.0);
        const double beta = std::pow(3.0 / (b * b), 0.75) / 32.0;
        const Eigen::VectorXd sigma = total.gradient_squared();

        // Inner grid: thresholded points, packed.
        std::vector<Eigen::Index> inner;
        for (Eigen::Index p = 0; p < n; ++p)
            if (total.rho(p) >= thresh)
                inner.push_back(p);
        const std::size_t ni = inner.size();
        std::vector<double> xp(ni), yp(ni), zp(ni), w0p(ni), kp(ni), rpw(ni);
        for (std::size_t j = 0; j < ni; ++j)
        {
            const Eigen::Index p = inner[j];
            const double r = total.rho(p);
            xp[j] = grid.points(p, 0), yp[j] = grid.points(p, 1), zp[j] = grid.points(p, 2);
            double w = sigma(p) / (r * r);
            w = C * w * w;
            w0p[j] = std::sqrt(w + pi43 * r);
            kp[j] = kvv * std::pow(r, 1.0 / 6.0);
            rpw[j] = r * grid.points(p, 3);
        }

        VV10Evaluation out;
        out.exc = Eigen::VectorXd::Zero(n);
        out.vrho = Eigen::VectorXd::Zero(n);
        out.vsigma = Eigen::VectorXd::Zero(n);
        // Each outer point is an independent sum over the inner points in a
        // fixed order: no cross-thread reduction, thread-count invariant.
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 64) if (!omp_in_parallel())
#endif
        for (Eigen::Index i = lo; i < hi; ++i)
        {
            const double r = total.rho(i);
            if (r < thresh)
                continue;
            const double g2 = sigma(i);
            double w0tmp = g2 / (r * r);
            w0tmp = C * w0tmp * w0tmp;
            const double w0 = std::sqrt(w0tmp + pi43 * r);
            const double dw0dr = (0.5 * pi43 * r - 2.0 * w0tmp) / w0;
            const double dw0dg = w0tmp * r / (g2 * w0);
            const double k = kvv * std::pow(r, 1.0 / 6.0);
            const double dkdr = k / 6.0;
            const double x = grid.points(i, 0), y = grid.points(i, 1), z = grid.points(i, 2);
            double F = 0.0, U = 0.0, W = 0.0;
            for (std::size_t j = 0; j < ni; ++j)
            {
                const double dx = xp[j] - x, dy = yp[j] - y, dz = zp[j] - z;
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double gp = r2 * w0p[j] + kp[j];
                const double g = r2 * w0 + k;
                const double gt = g + gp;
                const double inv = 1.0 / (g * gp * gt);
                const double t = rpw[j] * inv;
                F += t;
                // Exact algebraic identity: 1/g + 1/gt = gp*(g + gt) / (g*gp*gt).
                const double u = t * (gp * (g + gt) * inv);
                U += u;
                W += u * r2;
            }
            F *= -1.5;
            out.exc(i) = beta + 0.5 * F;
            out.vrho(i) = beta + F + 1.5 * (U * dkdr + W * dw0dr);
            // sigma = 0 (a nucleus-centred point of an s density) has no
            // gradient direction: its vsigma term carries no weight.
            out.vsigma(i) = g2 > 0.0 ? 1.5 * W * dw0dg : 0.0;
        }
        for (Eigen::Index i = lo; i < hi; ++i)
            out.energy += grid.points(i, 3) * total.rho(i) * out.exc(i);
        return out;
    }

} // namespace DFT
