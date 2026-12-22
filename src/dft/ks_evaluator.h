#ifndef DFT_KS_EVALUATOR_H
#define DFT_KS_EVALUATOR_H

#include <expected>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/types.h"
#include "base/wrapper.h"
#include "freq/hessian.h"
#include "functionals.h"
#include "integrals/shellpair.h"
#include "ks_scf.h"
#include "opt/geomopt.h"
#include "post_hf/mp2.h"
#include "prepared_system.h"
#include "udh_driver.h"

namespace DFT::Driver
{

    // The KS evaluator (A3 S4): one geometry, prepare -> KS SCF -> corrections
    // -> energy and gradient. The DFT twin of Opt::run_scf_gradient, and the one
    // place that decides what the energy and gradient at a geometry include
    // (dispersion, the double-hybrid PT2).

    // The KS SCF with the dispersion energy computed here and PT2 stationarity
    // read from the exchange functional.
    std::expected<Result, std::string> run_ks_scf_scaffold(
        HartreeFock::Calculator &calculator,
        PreparedSystem &prepared,
        const DFT::XC::Functional &x_functional,
        const DFT::XC::Functional &c_functional);

    // Adds the scaled double-hybrid PT2 energy to `result` and the published
    // results; no-op for other functionals. Non-null pointers receive the PT2
    // amplitudes for a gradient.
    std::expected<void, std::string> apply_post_ks_double_hybrid_correction(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const InitializedFunctionals &functionals,
        Result &result,
        HartreeFock::Correlation::RMP2Result *restricted_pt2_result = nullptr,
        HartreeFock::Correlation::UMP2Result *unrestricted_pt2_result = nullptr);

    // KS analytic gradient (wavefunction, XC, VV10, dispersion, PCM terms) of
    // the converged state, in the current working frame.
    std::expected<Eigen::MatrixXd, std::string> compute_analytic_ks_gradient(
        HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const InitializedFunctionals &functionals);

    std::expected<Eigen::MatrixXd, std::string> compute_analytic_dh_gradient(
        HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const InitializedFunctionals &functionals,
        const HartreeFock::Correlation::RMP2Result &pt2_result);

    std::expected<UDHGradientResult, std::string> compute_analytic_udh_gradient(
        HartreeFock::Calculator &calculator,
        PreparedSystem &prepared,
        const InitializedFunctionals &functionals,
        const HartreeFock::Correlation::UMP2Result &pt2);

    // Prepare the current geometry, converge, correct and differentiate.
    // `properties` non-null: also the IR/Raman property vector.
    std::expected<Eigen::MatrixXd, std::string> run_analytic_gradient_current_geometry(
        HartreeFock::Calculator &calculator,
        const InitializedFunctionals &functionals,
        Eigen::VectorXd *properties = nullptr);

    // A gradient computed in the symmetry-standardized frame, rotated back to
    // the input frame when symmetry reoriented the molecule (A3 S8).
    Eigen::MatrixXd rotate_gradient_to_requested_frame_if_needed(
        HartreeFock::Calculator &calculator,
        const Eigen::Ref<const Eigen::MatrixXd> &gradient_standard_frame,
        const Eigen::Ref<const Eigen::MatrixXd> &requested_frame_bohr);

    // The analytic RKS Hessian at the current geometry (docs/
    // ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step 2.2): the RHF route of
    // Freq::analytic_rhf_hessian with the XC terms, f_xc and the exact-exchange
    // fraction supplied here, on the grid fixed in space (no grid-weight
    // derivatives, as PySCF). Converges the reference first. LDA, closed
    // shell; the reason otherwise.
    std::optional<std::string> analytic_ks_hessian_refusal(
        const HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals);
    std::expected<HartreeFock::Freq::HessianResult, std::string> compute_analytic_ks_hessian(
        HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals);

    // The C4 runners over run_analytic_gradient_current_geometry. They hold a
    // reference to `functionals`, which must outlive them.
    HartreeFock::Opt::GradientRunner make_gradient_runner(const InitializedFunctionals &functionals);
    HartreeFock::Freq::DisplacementRunner make_displacement_runner(const InitializedFunctionals &functionals);

} // namespace DFT::Driver

#endif // DFT_KS_EVALUATOR_H
