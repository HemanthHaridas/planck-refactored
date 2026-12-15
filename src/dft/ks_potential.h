#ifndef DFT_KS_POTENTIAL_H
#define DFT_KS_POTENTIAL_H

// The KS potential for one prepared geometry: the density and XC on the grid
// (VV10 included) and the KS Fock matrices with J/K (A3 S1,
// docs/DRIVER_SERVICES_SCOPE.md).

#include <algorithm>
#include <expected>
#include <string>
#include <utility>

#include <Eigen/Dense>

#include "base/mpi_env.h"
#include "base/types.h"
#include "base/wrapper.h"
#include "ks_matrix.h"
#include "prepared_system.h"
#include "xc_grid.h"

namespace DFT::Driver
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

    // xc_point_begin/xc_point_end restrict XC assembly to this rank's slice and
    // reduce the nb^2 XC matrix internally (J/K reduce themselves). xc_point_end
    // < 0 (default) = whole grid, no reduce.
    std::expected<KSPotentialMatrices, std::string>
    assemble_current_ks_potential(
        HartreeFock::Calculator &calculator,
        PreparedSystem &prepared,
        const XCGridEvaluation &xc_grid,
        Eigen::Index xc_point_begin = 0,
        Eigen::Index xc_point_end = -1);

} // namespace DFT::Driver

#endif // DFT_KS_POTENTIAL_H
