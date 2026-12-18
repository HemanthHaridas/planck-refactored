#ifndef DFT_REPORT_H
#define DFT_REPORT_H

#include <Eigen/Dense>

#include "base/types.h"
#include "freq/hessian.h"
#include "opt/geomopt.h"
#include "scf/stability.h"
#include "tddft.h"

// Reporting (A3 S7, docs/DRIVER_SERVICES_SCOPE.md): the planck-dft output
// blocks, moved unchanged from driver.cpp and tddft.cpp, and the CLI run
// declared in driver.h. The workflows compute; these format what they return
// or published on the calculator.
namespace DFT::Driver
{

    void log_stability_report(const HartreeFock::SCF::StabilityReport &report);

    void print_gradient_report(const Eigen::Ref<const Eigen::MatrixXd> &gradient);

    // Publish a frequency analysis in Calculator::Results.
    void store_frequency_result(
        HartreeFock::Calculator &calculator,
        const HartreeFock::Freq::HessianResult &freq_result);

    void print_frequency_report(
        const HartreeFock::Calculator &calculator,
        const HartreeFock::Freq::HessianResult &freq_result);

    // Convergence, final energy, max|g| and the optimized geometry.
    void print_geometry_optimization_report(
        const HartreeFock::Calculator &calculator,
        const HartreeFock::Opt::GeomOptResult &opt_result);

    // The TDDFT root table and dominant configurations, then the
    // Gaussian-broadened UV-Vis spectrum: written to <checkpoint>.uvvis.dat,
    // with its strongest peaks printed.
    void print_linear_response_report(
        const HartreeFock::Calculator &calculator,
        const LinearResponseResult &response);

} // namespace DFT::Driver

#endif // DFT_REPORT_H
