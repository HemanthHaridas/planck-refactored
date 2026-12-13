#ifndef HF_WORKING_STATE_H
#define HF_WORKING_STATE_H

#include <expected>
#include <string>
#include <vector>

#include "base/types.h"
#include "integrals/shellpair.h"
#include "io/checkpoint.h"

namespace HartreeFock
{
    namespace SCF
    {
        // Recomputes the geometry-derived working state that SCF consumes.
        //
        // Assumes calc._shells has already been built from the current
        // _molecule (read_gbs_basis or equivalent), and calc.initialize() has
        // run. Calls calc.recompute_nuclear_repulsion() is NOT done here —
        // the geomopt/freq inner loops already do it explicitly, and the
        // driver wants control over when it fires.
        //
        // What this does:
        //   1. Builds shell pairs from the current shells.
        //   2. Computes Cartesian S, T, V using the calc._integral._engine
        //      and the current integral-symmetry ops.
        //   3. Stores the working-basis 1e matrices on calc:
        //        Cartesian mode: _overlap = S,           _hcore = T + V
        //        Spherical mode: _overlap = C·S·Cᵀ,      _hcore = C·(T+V)·Cᵀ
        //
        // Returns the shell pairs that were built — callers use them for the
        // immediately-following SCF and gradient calls.
        //
        // This is the spherical-aware version of the basis-rebuild block
        // that lives inline at the top of src/driver.cpp. The geomopt and
        // freq inner loops (src/opt/geomopt.cpp, src/freq/hessian.cpp) call
        // this helper at every geometry step to stay in sync with the
        // driver's spherical-aware setup; without it, Cartesian-stored
        // _overlap / _hcore would silently break the spherical SCF at
        // displaced geometries. (C itself needs nothing per geometry:
        // read_gbs_basis row-normalizes it from same-centre overlaps, which
        // do not depend on the geometry.)
        std::expected<std::vector<HartreeFock::ShellPair>, std::string>
        rebuild_basis_dependent_state(HartreeFock::Calculator &calc);

        // Drops the symmetry-adapted (SAO) basis and the full point-group
        // operations built on it (both are frame-bound) and turns both off.
        void reset_sao_state(HartreeFock::Calculator &calc);

        enum class DensityReuse
        {
            None,         // start the next SCF from its own guess
            IfCompatible, // carry the last density over when its provenance matches
        };

        struct GeometryMove
        {
            std::vector<HartreeFock::ShellPair> shell_pairs;
            bool density_reused = false; // false: the caller supplies the guess
        };

        // The one move of a calculation to its current _molecule._standard (Bohr):
        // syncs the coordinate frames, drops the SAO basis, re-reads the basis,
        // resets the SCF state and the published results (Calculator::Results),
        // clears _eri, recomputes nuclear repulsion and rebuilds the working
        // one-electron state (rebuild_basis_dependent_state). With IfCompatible
        // the previous density carries over only when its DensityProvenance
        // matches the new state's. Symmetry policy, PCM and grids stay with the
        // callers (docs/CALCULATION_STATE_OWNERSHIP_SCOPE.md).
        std::expected<GeometryMove, std::string>
        move_to_geometry(HartreeFock::Calculator &calc, DensityReuse reuse);

        // Open-shell UHF/UKS from `guess hcore` can converge to a symmetry-
        // trapped saddle that SCF convergence cannot detect (docs/KS_STABILITY.md).
        void warn_open_shell_hcore_guess(const HartreeFock::Calculator &calc);

        // Steps 2-3 above for shell pairs the caller already built: Cartesian
        // S, T, V (+ ECP) brought to the working basis as _overlap, _hcore.
        std::expected<void, std::string> compute_working_one_electron(
            HartreeFock::Calculator &calc, const std::vector<HartreeFock::ShellPair> &shellpairs);

        // Cross-basis checkpoint restart: project the occupied orbitals stored in
        // `mos` (another basis) onto the current working basis and store them as
        // the guess density (RHF: total in alpha; UHF/ROHF: alpha and beta).
        // Expects calc._overlap to hold the current working overlap
        // (compute_working_one_electron). The cross overlap is built in the
        // working basis on both sides, so spherical restarts are exact.
        // Refuses (returns the reason) when the ECP cores differ, or in a
        // spherical basis when the checkpoint is not spherical; the caller then
        // falls back to its default guess. Shared by hartree-fock and planck-dft.
        std::expected<void, std::string> project_checkpoint_density(
            HartreeFock::Calculator &calc, const HartreeFock::Checkpoint::MOData &mos);
    } // namespace SCF
} // namespace HartreeFock

#endif // !HF_WORKING_STATE_H
