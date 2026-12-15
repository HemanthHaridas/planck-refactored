#ifndef DFT_PREPARED_SYSTEM_H
#define DFT_PREPARED_SYSTEM_H

#include <optional>
#include <utility>
#include <vector>

#include "ao_grid.h"
#include "base/grid.h"
#include "integrals/shellpair.h"
#include "solvation/pcm.h"

namespace DFT::Driver
{

    struct PreparedSystem
    {
        std::vector<HartreeFock::ShellPair> shell_pairs;
        MolecularGrid molecular_grid;
        // AO values/gradients, screened per point block. The SCF density, XC
        // matrix and XC gradient run on it directly.
        ScreenedAOGrid ao_blocks;
        // Dense arrays for the consumers not yet ported to blocks (Hessian-
        // vector products, double hybrids, TDDFT), built from ao_blocks on
        // first use. Set ao_blocks only through set_ao_blocks.
        mutable std::optional<AOGridEvaluation> ao_dense;
        [[nodiscard]] const AOGridEvaluation &dense_ao() const
        {
            if (!ao_dense)
                ao_dense = to_dense(ao_blocks);
            return *ao_dense;
        }
        void set_ao_blocks(ScreenedAOGrid blocks)
        {
            ao_blocks = std::move(blocks);
            ao_dense.reset();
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

} // namespace DFT::Driver

#endif // DFT_PREPARED_SYSTEM_H
