#ifndef PLANCK_DFT_DISPERSION_H
#define PLANCK_DFT_DISPERSION_H

#include <expected>
#include <string>

#include <Eigen/Dense>

#include "base/types.h"

// Grimme D3 dispersion through simple-dftd3 (docs/DISPERSION_D3.md) and D4
// through dftd4 (docs/DISPERSION_D4.md; EEQ charges for the molecule's
// total charge, ATM three-body on, as dftd4 defaults). A function
// of the nuclear geometry only, so it enters exactly where nuclear repulsion
// does: one energy in the KS-SCF total and one gradient in the KS gradient.
namespace DFT::Dispersion
{
    struct Result
    {
        double energy = 0.0;      // Eh
        Eigen::MatrixXd gradient; // natoms x 3, Eh/Bohr, frame of _molecule._standard
    };

    // Zero energy and gradient when `dispersion none`. Ghost atoms carry no
    // dispersion (zero gradient rows). Needs resolved _exchange_id/_correlation_id.
    std::expected<Result, std::string> compute(const HartreeFock::Calculator &calculator);

    // The same at another geometry (natoms x 3, Bohr, frame of _standard).
    std::expected<Result, std::string> compute_at(const HartreeFock::Calculator &calculator,
                                                  const Eigen::MatrixXd &geometry);

    // The dispersion Hessian (3N x 3N, Eh/Bohr², atom-major, symmetrized) by
    // central differences of the analytic gradient: 6N evaluations, no SCF.
    // Dispersion depends on the nuclei alone, so the analytic KS Hessian adds
    // it as a block with no orbital response (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md).
    // At step 1e-4 Bohr the truncation error, O(step²) times the gradient's
    // third derivative, and the rounding error, O(1e-16/step), are both small.
    std::expected<Eigen::MatrixXd, std::string> hessian(const HartreeFock::Calculator &calculator,
                                                        double step = 1e-4);

    // simple-dftd3 / dftd4 parameter-set name: dispersion_functional if set, else
    // derived from the resolved libxc functionals.
    std::expected<std::string, std::string> parameter_set_name(const HartreeFock::OptionsDFT &dft);
} // namespace DFT::Dispersion

#endif
