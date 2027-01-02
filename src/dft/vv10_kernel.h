#ifndef DFT_VV10_KERNEL_H
#define DFT_VV10_KERNEL_H

#include <cstddef>
#include <expected>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "ao_grid.h"
#include "base/grid.h"
#include "base/types.h"

namespace DFT
{
    struct VV10KernelOptions
    {
        // Symmetric density threshold (inner == outer). 1e-6 drops ~5% of
        // pairs at ~2e-6 meV error while preserving exact symmetry; tests
        // matching PySCF point-for-point can pass 1e-8.
        double density_threshold = 1e-6;
        // Enable symmetric 3D octree (H-matrix) compression for well-separated
        // far-field leaf box pairs. Small molecules where all leaf boxes are
        // adjacent fall back automatically to the exact tiled near-field loop.
        bool use_octree = true;
        // Maximum points per cluster leaf box (also the tile size for the
        // symmetric upper-triangle near-field loop).
        int octree_leaf_size = 128;
        // Standard H-matrix admissibility: max(diam(u), diam(v)) <= eta * dist(u, v).
        double octree_eta = 1.0;
        // Relative Frobenius tolerance for pivoted ACA on weighted far-field
        // 3|u| x 3|v| blocks.
        double far_field_tol = 1e-4;
        // Maximum rank per far-field block before falling back to direct near-field.
        int max_far_rank = 64;
        // Hard memory cap (in MiB) for stored far-field (U, V) factors; excess
        // smaller candidates are demoted to near-field to avoid DRAM thrashing.
        std::size_t max_far_memory_mb = 512;
    };

    struct VV10KernelStats
    {
        Eigen::Index total_points = 0;
        Eigen::Index active_points = 0;
        std::size_t node_count = 0;
        std::size_t leaf_count = 0;
        std::size_t near_tile_pairs = 0;
        std::size_t far_block_pairs = 0;
        std::size_t near_point_pairs = 0;
        std::size_t far_point_pairs = 0;
        std::size_t far_memory_bytes = 0;
        double avg_far_rank = 0.0;
        double prepare_seconds = 0.0;
    };

    struct VV10KernelData;

    // Physics-conserving VV10 nonlocal correlation response kernel
    // (docs/VV10_RESPONSE.md, docs/VV10_HMATRIX_TREE.md): exact second variation of E_c^nl
    // in fp64 on a single consistent grid (inner == outer), using symmetric
    // upper-triangle near-field tiling and pre-compressed symmetric far-field
    // blocks. Depends only on the total trial density dP_total = dP_a + dP_b.
    class VV10Kernel
    {
        std::shared_ptr<const VV10KernelData> data_;
        explicit VV10Kernel(std::shared_ptr<const VV10KernelData> data) : data_(std::move(data)) {}
        friend std::expected<VV10Kernel, std::string> prepare_vv10_kernel(
            const MolecularGrid &grid,
            std::shared_ptr<const ScreenedAOGrid> ao,
            const Eigen::Ref<const Eigen::MatrixXd> &ground_total_density,
            double b,
            double C,
            const VV10KernelOptions &options);

    public:
        VV10Kernel() = default;
        [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(data_); }

        [[nodiscard]] std::expected<Eigen::MatrixXd, std::string>
        apply(const Eigen::Ref<const Eigen::MatrixXd> &trial_total_density) const;

        [[nodiscard]] std::expected<std::vector<Eigen::MatrixXd>, std::string>
        apply_batch(const std::vector<Eigen::MatrixXd> &trial_total_densities) const;

        [[nodiscard]] VV10KernelStats stats() const;
    };

    [[nodiscard]] std::expected<VV10Kernel, std::string> prepare_vv10_kernel(
        const MolecularGrid &grid,
        std::shared_ptr<const ScreenedAOGrid> ao,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_total_density,
        double b,
        double C,
        const VV10KernelOptions &options = {});

    // Build a PySCF NWChem-pruned molecular grid at an arbitrary PySCF level
    // (0 = ultra-coarse response, 1 = coarse response, 3 = SCF default) and
    // its screened Cartesian AO blocks.
    struct VV10ResponseGrid
    {
        MolecularGrid grid;
        std::shared_ptr<const ScreenedAOGrid> ao;
    };

    [[nodiscard]] std::expected<VV10ResponseGrid, std::string> build_vv10_response_grid(
        const HartreeFock::Molecule &molecule,
        const HartreeFock::Basis &basis,
        int pyscf_level);

} // namespace DFT

#endif // DFT_VV10_KERNEL_H
