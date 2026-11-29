#ifndef HF_POPULATIONS_POLARIZABILITY_H
#define HF_POPULATIONS_POLARIZABILITY_H

#include <Eigen/Core>
#include <expected>
#include <functional>
#include <utility>
#include <string>
#include <vector>

#include "base/types.h"
#include "integrals/shellpair.h"

namespace HartreeFock::Properties
{
    // Static dipole polarizability α_kl = −∂²E/∂F_k∂F_l = ∂μ_k/∂F_l of a
    // converged RHF or UHF reference (docs/RAMAN_SCOPE.md step 2), in a.u.,
    // in the frame of the SCF (the standard frame when symmetry is on).
    //
    // A field F_l adds F_l·D_l to H_core (D = ⟨μ|r|ν⟩, the step-1 term). The
    // first-order orbital rotation U^l solves A U^l = −(D_l)_vo with the SCF's
    // own orbital Hessian (Correlation::OrbitalHessian, exact or RI-fitted),
    // and with μ_el = −tr(P D):
    //   RHF: α_kl = −4 Σ_ai (D_k)_ai U^l_ai
    //   UHF: α_kl = −2 Σ_σ Σ_ai (D_k^σ)_ai U^{l,σ}_ai
    // The first-order rotations (U^α, U^β), each n_virt × n_occ, solving
    // A U = −(D_l)_vo for one field direction l given its per-spin (D_l)_vo.
    using SpinResponseSolver = std::function<std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>(
        const Eigen::MatrixXd &D_alpha_vo, const Eigen::MatrixXd &D_beta_vo)>;

    // α from any linear-response solver: the one assembly the SCF (CPHF) and
    // KS (CPKS) paths share. A restricted reference passes equal spins (the
    // field is a singlet perturbation, U^α = U^β).
    std::expected<Eigen::Matrix3d, std::string> polarizability_from_response(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const SpinResponseSolver &solve);

    std::expected<Eigen::Matrix3d, std::string> compute_scf_polarizability(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs);

    // Prints α (or the failure as a warning) with its isotropic mean and
    // anisotropy, and caches it on the calculator for the results JSON. Shared
    // by the SCF path and the KS (CPKS) path in planck-dft; `method` names the
    // response ("SCF (CPHF)", "KS (CPKS)").
    void log_polarizability(HartreeFock::Calculator &calculator,
                            const std::expected<Eigen::Matrix3d, std::string> &alpha,
                            const std::string &method);

    // compute_scf_polarizability, then log_polarizability.
    void log_polarizability_report(HartreeFock::Calculator &calculator,
                                   const std::vector<HartreeFock::ShellPair> &shell_pairs);
} // namespace HartreeFock::Properties

#endif
