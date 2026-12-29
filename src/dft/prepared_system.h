#ifndef DFT_PREPARED_SYSTEM_H
#define DFT_PREPARED_SYSTEM_H

#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ao_grid.h"
#include "base/grid.h"
#include "base/types.h"
#include "integrals/shellpair.h"
#include "solvation/pcm.h"

namespace DFT
{
    struct UDHGradientResult;

    struct Options
    {
        bool use_symmetry = true;
        bool use_sao_blocking = true;
        bool save_checkpoint = false;
        bool print_grid_summary = true;
        // Validation-only capture of the detailed UKS global-DH ledger.  A
        // null pointer is the normal production route; the qualified gradient
        // is still computed and reported without retaining this sidecar.
        UDHGradientResult *udh_gradient_validation = nullptr;
        // Validation-only coefficient sweep on the same parent functional;
        // ignored without the ledger pointer. No input/CLI keyword exposes it.
        std::optional<double> udh_pt2_scale_validation;
    };

    struct PreparedSystem
    {
        std::vector<HartreeFock::ShellPair> shell_pairs;
        MolecularGrid molecular_grid;
        // AO values/gradients, screened per point block. Every grid consumer
        // runs on it: the SCF density, XC matrix and XC gradient directly, the
        // f_xc kernels by sharing it (ao_blocks_shared), never copying, and
        // the DH XC-II term one dense block at a time (sum_dense_ao_blocks).
        // Set it only through set_ao_blocks.
        std::shared_ptr<const ScreenedAOGrid> ao_shared = std::make_shared<const ScreenedAOGrid>();
        [[nodiscard]] const ScreenedAOGrid &ao_blocks() const { return *ao_shared; }
        [[nodiscard]] const std::shared_ptr<const ScreenedAOGrid> &ao_blocks_shared() const { return ao_shared; }
        // No whole-grid dense AO arrays exist (docs/DFT_DENSE_AO_RETIREMENT.md).
        void set_ao_blocks(ScreenedAOGrid blocks)
        {
            ao_shared = std::make_shared<const ScreenedAOGrid>(std::move(blocks));
        }
        GridPreset grid_preset;
        // The immutable quadrature policy used to build molecular_grid.  Keep
        // it beside the geometry-dependent grid so derivative/rebuild paths
        // cannot accidentally re-resolve a different rule.
        ResolvedGridSpec grid_spec;
        std::optional<HartreeFock::Solvation::PCMState> pcm;
        // VV10 nonlocal correlation (docs/META_GGA_SCOPE.md step 4): its own
        // grid, PySCF's nlcgrids default (level 3, NWChem pruning =
        // pyscf-nwchem-2.13@normal), and the functional's (b, C). Absent
        // unless the exchange functional carries VV10.
        struct VV10Grid
        {
            MolecularGrid grid;
            ScreenedAOGrid ao;
            double b = 0.0, C = 0.0;
        };
        std::optional<VV10Grid> vv10;
    };

    std::expected<DFT::ResolvedGridSpec, std::string> resolve_calculator_grid_spec(
        const HartreeFock::Calculator &calculator);

    // The main grid, its screened AOs and the VV10 grid for the current
    // geometry; every prepare path builds its grids here.
    std::expected<void, std::string> build_prepared_grids(
        const HartreeFock::Calculator &calculator, PreparedSystem &prepared);

    // A displaced geometry: SCF::move_to_geometry, grids, PCM, and a fresh
    // guess unless the previous density carries over.
    std::expected<PreparedSystem, std::string> prepare_current_geometry(
        HartreeFock::Calculator &calculator,
        bool preserve_previous_density);

    // Grids and PCM for the current geometry without touching the SCF state.
    std::expected<PreparedSystem, std::string> prepare_quadrature_for_calculator(
        HartreeFock::Calculator &calculator);

    // The input geometry: symmetry, basis, checkpoint restart, one-electron
    // integrals, SAO basis, grids, PCM and the initial guess.
    std::expected<PreparedSystem, std::string>
    prepare(HartreeFock::Calculator &calculator, const Options &options = {});

} // namespace DFT

#endif // DFT_PREPARED_SYSTEM_H
