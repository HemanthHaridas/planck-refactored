#ifndef DFT_KS_SCF_H
#define DFT_KS_SCF_H

#include <expected>
#include <string>

#include "base/types.h"
#include "base/wrapper.h"
#include "prepared_system.h"

namespace DFT::Driver
{

    struct Result
    {
        double total_energy = 0.0;
        double xc_energy = 0.0;
        double integrated_electrons = 0.0;
        double solvation_energy = 0.0;
        double dispersion_energy = 0.0; // D3 or D4, already in total_energy
        double pt2_energy = 0.0;        // scaled double-hybrid PT2, already in total_energy
        bool converged = false;
    };

    // What the KS SCF takes from its caller rather than computing (A3 S3):
    // the D3/D4 energy, which only the workflow library may compute, and
    // whether a double hybrid's PT2 needs the stationary physical KS state.
    struct KsScfInputs
    {
        double dispersion_energy = 0.0;
        bool require_pt2_stationarity = false;
    };

    // Converge the RKS or UKS equations for a prepared system, starting from
    // the density in calculator._info._scf. The shared engine for the initial
    // single point, displaced geometries and geometry optimization.
    std::expected<Result, std::string> run_ks_scf(
        HartreeFock::Calculator &calculator,
        PreparedSystem &prepared,
        const DFT::XC::Functional &x_functional,
        const DFT::XC::Functional &c_functional,
        const KsScfInputs &inputs);

} // namespace DFT::Driver

#endif // DFT_KS_SCF_H
