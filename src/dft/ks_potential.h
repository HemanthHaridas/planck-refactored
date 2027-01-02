#ifndef DFT_KS_POTENTIAL_H
#define DFT_KS_POTENTIAL_H

// The KS potential for one prepared geometry: the density and XC on the grid
// (VV10 included) and the KS Fock matrices with J/K (A3 S1,
// docs/DRIVER_SERVICES.md).

#include <algorithm>
#include <expected>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>

#include <Eigen/Dense>

#include "base/mpi_env.h"
#include "base/types.h"
#include "base/wrapper.h"
#include "ks_matrix.h"
#include "prepared_system.h"
#include "xc_grid.h"

namespace DFT
{

    // MPI grid partition: this rank's contiguous slice [begin, end) of the
    // npoints grid points, split as evenly as possible. Serial builds get
    // rank 0 / size 1 => [0, npoints), i.e. all points, so the sliced grid
    // calls degrade to the whole-grid form. The remainder (npoints % size) is
    // spread one-per-rank across the low ranks so slices differ by at most one
    // point. Contiguous (not strided) keeps each rank's points spatially
    // coherent for AO screening; the reduce is a sum so order does not matter.
    inline std::pair<Eigen::Index, Eigen::Index>
    mpi_grid_slice(Eigen::Index npoints)
    {
        const Eigen::Index size = static_cast<Eigen::Index>(HartreeFock::Mpi::size());
        const Eigen::Index rank = static_cast<Eigen::Index>(HartreeFock::Mpi::rank());
        if (size <= 1)
            return {0, npoints};
        const Eigen::Index base = npoints / size;
        const Eigen::Index rem = npoints % size;
        const Eigen::Index begin = rank * base + std::min(rank, rem);
        const Eigen::Index end = begin + base + (rank < rem ? 1 : 0);
        return {begin, end};
    }

    // This rank's share of the main grid as a grid of its own: whole AO blocks,
    // so every block a rank evaluates is a block of the full grid. A term that
    // is a sum over grid points (the f_xc response, XC-II, the KS XC gradient)
    // runs unchanged on `grid` and `ao`, and its caller sums the parts with
    // reduce(). Serial, inside Mpi::ScopedLocal, or with fewer blocks than
    // ranks, it is the full grid, not copied, and reduce() does nothing.
    // It borrows `prepared` when not split: do not outlive it.
    // ponytail: copies its share of the AO blocks (1/size of what every rank
    // already holds); make ScreenedAOGrid a view if that memory ever matters.
    struct RankGrid
    {
        std::shared_ptr<const MolecularGrid> grid;
        std::shared_ptr<const ScreenedAOGrid> ao;
        bool split = false;

        explicit RankGrid(const PreparedSystem &prepared)
            : grid(std::shared_ptr<const void>{}, &prepared.molecular_grid), ao(prepared.ao_blocks_shared())
        {
            const ScreenedAOGrid &full = *ao;
            const Eigen::Index nblocks = full.nblocks();
            if (!HartreeFock::Mpi::distributed() || nblocks < HartreeFock::Mpi::size() ||
                grid->points.rows() != full.npoints())
                return;
            split = true;
            const auto [b0, b1] = mpi_grid_slice(nblocks);
            const Eigen::Index p0 = b0 * kAOBlock;
            const Eigen::Index n = std::min(b1 * kAOBlock, full.npoints()) - p0;

            MolecularGrid g;
            g.points = grid->points.middleRows(p0, n);
            g.owner = grid->owner.segment(p0, n);
            g.atomic_weights = grid->atomic_weights.segment(p0, n);
            g.partition_weights = grid->partition_weights.segment(p0, n);

            ScreenedAOGrid a;
            a.npts = n;
            a.nb = full.nb;
            a.cols.assign(full.cols.begin() + b0, full.cols.begin() + b1);
            a.offset.assign(full.offset.begin() + b0, full.offset.begin() + b1);
            const std::size_t first = a.offset.front();
            const std::size_t last = b1 < nblocks ? full.offset[static_cast<std::size_t>(b1)] : full.buffer.size();
            for (auto &o : a.offset)
                o -= first;
            a.buffer.assign(full.buffer.begin() + static_cast<std::ptrdiff_t>(first),
                            full.buffer.begin() + static_cast<std::ptrdiff_t>(last));

            grid = std::make_shared<const MolecularGrid>(std::move(g));
            ao = std::make_shared<const ScreenedAOGrid>(std::move(a));
        }

        // Sums the ranks' parts in place. Every rank must call it, a failed one
        // with its error (and no parts): then all ranks fail, instead of the
        // others waiting in a reduction the failed rank never reaches.
        [[nodiscard]] std::expected<void, std::string>
        reduce(const std::string &error, std::initializer_list<Eigen::MatrixXd *> parts) const
        {
            const bool failed = !error.empty();
            if (split ? HartreeFock::Mpi::any_rank(failed) : failed)
                return std::unexpected(error.empty() ? "the grid term failed on another MPI rank" : error);
            if (split)
                for (Eigen::MatrixXd *m : parts)
                    HartreeFock::Mpi::allreduce_inplace(m->data(), static_cast<std::size_t>(m->size()));
            return {};
        }
    };

    // Sum the slice-local XC energy scalars across ranks so the full-grid totals
    // feed the SCF energy and the electron-count check. Per-point arrays inside
    // xc_grid stay slice-local (each rank only assembles its own points), so
    // ONLY these reduced scalars are touched. No-op when serial.
    inline void reduce_partial_xc_scalars(XCGridEvaluation &xc_grid)
    {
        if (!HartreeFock::Mpi::distributed())
            return;
        double scalars[5] = {
            xc_grid.total_energy, xc_grid.exchange_energy,
            xc_grid.correlation_energy, xc_grid.integrated_electrons, xc_grid.nlc_energy};
        HartreeFock::Mpi::allreduce_inplace(scalars, 5);
        xc_grid.total_energy = scalars[0];
        xc_grid.exchange_energy = scalars[1];
        xc_grid.correlation_energy = scalars[2];
        xc_grid.integrated_electrons = scalars[3];
        xc_grid.nlc_energy = scalars[4];
    }

    // slice_begin/slice_end restrict the density/XC evaluation to this rank's
    // grid-point slice (MPI). slice_end < 0 (default) = whole grid; the
    // gradient/TDDFT callers pass no slice and stay byte-identical. The returned
    // xc_grid's total_energy / integrated_electrons are then PARTIAL (slice
    // only) and must be scalar-reduced by the SCF caller before use.
    std::expected<XCGridEvaluation, std::string>
    evaluate_current_density_and_xc(
        const HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        Eigen::Index slice_begin = 0,
        Eigen::Index slice_end = -1);

    // Incremental direct J/K cache across KS-SCF iterations: contracts
    // dP = P_k - P_{k-1} with Haser-Ahlrichs density-weighted block screening,
    // resetting periodically to prevent drift.
    struct IncrementalKSJKState
    {
        bool valid = false;
        int steps_since_reset = 0;
        Eigen::MatrixXd total_density;
        Eigen::MatrixXd alpha_density;
        Eigen::MatrixXd beta_density;
        Eigen::MatrixXd coulomb;
        Eigen::MatrixXd fr_ka;
        Eigen::MatrixXd fr_kb;
        Eigen::MatrixXd sr_ka;
        Eigen::MatrixXd sr_kb;
        void reset() noexcept
        {
            valid = false;
            steps_since_reset = 0;
        }
    };

    // xc_point_begin/xc_point_end restrict XC assembly to this rank's slice and
    // reduce the nb^2 XC matrix internally (J/K reduce themselves). xc_point_end
    // < 0 (default) = whole grid, no reduce.
    std::expected<KSPotentialMatrices, std::string>
    assemble_current_ks_potential(
        HartreeFock::Calculator &calculator,
        PreparedSystem &prepared,
        const XCGridEvaluation &xc_grid,
        Eigen::Index xc_point_begin = 0,
        Eigen::Index xc_point_end = -1,
        IncrementalKSJKState *inc_jk = nullptr);

} // namespace DFT

#endif // DFT_KS_POTENTIAL_H
