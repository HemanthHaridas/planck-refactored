#ifndef HF_BSSE_COUNTERPOISE_H
#define HF_BSSE_COUNTERPOISE_H

#include <expected>
#include <functional>
#include <string>
#include <string_view>

#include "base/types.h"

namespace HartreeFock
{
    namespace BSSE
    {
        // The five energies of a Boys–Bernardi counterpoise calculation for a
        // dimer A···B and the three quantities derived from them, in Hartree.
        struct CounterpoiseEnergies
        {
            double dimer = 0.0;     // E(AB) in the dimer basis
            double mono_a = 0.0;    // E(A) in A's own (monomer) basis
            double mono_b = 0.0;    // E(B) in B's own (monomer) basis
            double mono_a_cp = 0.0; // E(A)* in the dimer basis (B ghosted)
            double mono_b_cp = 0.0; // E(B)* in the dimer basis (A ghosted)

            double bsse = 0.0;            // [E(A)*-E(A)] + [E(B)*-E(B)]  (<= 0)
            double interaction_raw = 0.0; // E(AB) - E(A) - E(B)
            double interaction_cp = 0.0;  // E(AB) - E(A)* - E(B)*  (= raw - bsse)
        };

        // The requested method's energies, and those of its reference (the SCF
        // or KS energy) alone: their difference is the correlation part, which
        // converges differently with the basis (docs/HF_COUNTERPOISE_SCOPE.md
        // step 3). correlated is false when every total is its reference.
        struct CounterpoiseResult
        {
            CounterpoiseEnergies total;
            CounterpoiseEnergies reference;
            bool correlated = false;
        };

        // Runs one prepared sub-Calculator (sub-molecule, ghosts, options set)
        // and returns its total energy; when it added a correlation energy
        // (_results.have_correlated_total_energy), its reference energy is read
        // back from _results.total_energy. The orchestration is the same for every
        // method; only this differs (each driver passes its own single point).
        using SubCalcRunner =
            std::function<std::expected<double, std::string>(HartreeFock::Calculator &)>;

        // Run the full counterpoise procedure described by calculator._bsse.
        // The parent calculator must already be parsed (molecule, basis, scf
        // options) with _coordinates in Bohr; this function builds the five
        // sub-calculations, runs each through `run_sub`, prints a report, and
        // returns the energy decomposition. Errors propagate as strings.
        std::expected<CounterpoiseResult, std::string>
        run_counterpoise(const HartreeFock::Calculator &parent, const SubCalcRunner &run_sub);

        // The results JSON of a counterpoise run (--json): every energy above,
        // the reference part with an _scf suffix and, for BSSE and the
        // interactions, the correlation part with a _correlation suffix. It
        // opens with the calculation's identity (io/results_json.h, B8).
        std::expected<void, std::string> dump_counterpoise_json(const HartreeFock::Calculator &calculator,
                                                                const CounterpoiseResult &result,
                                                                const std::string &path, std::string_view program);
    } // namespace BSSE
} // namespace HartreeFock

#endif // !HF_BSSE_COUNTERPOISE_H
