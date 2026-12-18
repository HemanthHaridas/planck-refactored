#ifndef HF_REPORT_H
#define HF_REPORT_H

#include <vector>

#include <Eigen/Dense>

#include "base/types.h"
#include "freq/hessian.h"
#include "opt/geomopt.h"
#include "scf/stability.h"

// Reporting (A3 H4, docs/DRIVER_SERVICES_SCOPE.md): the hartree-fock output
// blocks, moved unchanged from hf_driver.cpp. The driver computes; these
// format what it passes or published on the calculator. The KS twin is
// dft/report.h.
namespace HartreeFock::Driver
{
    // The input options, as read.
    void log_input_options(const HartreeFock::Calculator &calculator);

    // The input coordinates and, when symmetry reoriented them, the standard ones.
    void log_coordinates(const HartreeFock::Calculator &calculator);

    // The lowest orbital-Hessian eigenvalue of every channel.
    void log_stability_report(const HartreeFock::SCF::StabilityReport &report);

    // The MO table, with irrep labels when they are assigned.
    void log_mo_table(const HartreeFock::Calculator &calculator);

    void log_population_report(const HartreeFock::Calculator &calculator);

    // Computes the moments, publishes them in Calculator::Results and prints them.
    void log_multipole_report(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs);

    void log_gradient_report(const Eigen::MatrixXd &grad);

    // Convergence, final energy, max|g| and the optimized geometry.
    void log_geometry_optimization_report(
        const HartreeFock::Calculator &calculator,
        const HartreeFock::Opt::GeomOptResult &opt_result);

    // Frequencies, zero-point energy, vibrational spectrum and normal modes.
    void log_frequency_report(
        const HartreeFock::Calculator &calculator,
        const HartreeFock::Freq::HessianResult &freq_result);
} // namespace HartreeFock::Driver

#endif // HF_REPORT_H
