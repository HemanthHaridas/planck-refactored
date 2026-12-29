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
    // converged RHF or UHF reference (docs/IR_RAMAN_SPECTRA.md step 2), in a.u.,
    // in the frame of the SCF (the standard frame when symmetry is on).
    //
    // A field F_l adds F_l·D_l to H_core (D = ⟨μ|r|ν⟩, the step-1 term). The
    // first-order orbital rotation U^l solves A U^l = −(D_l)_vo with the SCF's
    // own orbital Hessian (Correlation::OrbitalHessian, exact or RI-fitted),
    // and with μ_el = −tr(P D):
    //   RHF: α_kl = −4 Σ_ai (D_k)_ai U^l_ai
    //   UHF: α_kl = −2 Σ_σ Σ_ai (D_k^σ)_ai U^{l,σ}_ai
    // The first-order rotations (U^α, U^β), each n_virt × n_occ, solving
    // A U = −(D_l)_vo for every field direction l at once, given the
    // per-spin (D_l)_vo of each: one block solve, so an operator that batches
    // its actions (OrbitalHessian::apply) pays one integral pass per
    // iteration for all directions.
    using SpinResponseSolver =
        std::function<std::expected<std::vector<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>>, std::string>(
            const std::vector<Eigen::MatrixXd> &D_alpha_vo, const std::vector<Eigen::MatrixXd> &D_beta_vo)>;

    // α from any linear-response solver: the one assembly the SCF (CPHF) and
    // KS (CPKS) paths share. A restricted reference passes equal spins (the
    // field is a singlet perturbation, U^α = U^β).
    std::expected<Eigen::Matrix3d, std::string> polarizability_from_response(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const SpinResponseSolver &solve);

    // The frequency of `laser_wavelength` (nm) in a.u., 0 when unset (static).
    double laser_frequency(const HartreeFock::Calculator &calculator);

    // Dynamic α(ω) (docs/IR_RAMAN_SPECTRA.md step 6). The linear-response pair
    //   (A + B) U − ω M W = −D_vo,   (A − B) W − ω M U = 0,
    // with U = (X + Y)/2 and W = (X − Y)/2, is one symmetric system on
    // [U; W], solved by GMRES with the orbital-gap diagonal on both halves; α
    // then assembles from U exactly as the static α (ω = 0 gives W = 0 and
    // the static equations). M is the time-derivative metric, diagonal in the
    // packing: the identity for RHF and UHF, n_p − n_q for ROHF
    // (docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md Part B). The actions act on packed a-major rotations,
    // spin-stacked [α | β], one vector per column; `restricted` means one
    // block with U^β = U^α. `paired` applies (A + B) to its first argument
    // and (A − B) to its second in one integral pass, so each GMRES iteration
    // costs one pass; the static solver uses only `plus`.
    using BatchResponseAction = std::function<std::expected<Eigen::MatrixXd, std::string>(const Eigen::MatrixXd &)>;
    using PairedResponseAction = std::function<std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>(
        const Eigen::MatrixXd &X_plus, const Eigen::MatrixXd &X_minus)>;
    struct ResponsePair
    {
        BatchResponseAction plus;    // (A + B)
        PairedResponseAction paired; // ((A + B) X_plus, (A − B) X_minus), dynamic only
        Eigen::VectorXd diagonal;  // e_a − e_i
        Eigen::VectorXd metric;    // M; empty means the identity
        int n_occ_a = 0, n_virt_a = 0, n_occ_b = 0, n_virt_b = 0;
        bool restricted = false;
    };
    // (A + B) U = −D_vo, the static response.
    SpinResponseSolver static_response_solver(const ResponsePair &pair);
    SpinResponseSolver frequency_response_solver(const ResponsePair &pair, double omega);
    // The pair solve itself: B holds the packed right-hand sides −D_vo (one
    // column per field), the result the stacked solutions [U; W], 2n rows.
    std::expected<Eigen::MatrixXd, std::string> solve_frequency_response(const ResponsePair &pair, double omega,
                                                                         const Eigen::MatrixXd &B);

    // The SCF's own (A + B) and (A − B) (OrbitalHessian::apply / minus, exact
    // or RI-fitted), RHF or UHF from the converged reference.
    ResponsePair scf_response_pair(const HartreeFock::Calculator &calculator,
                                   const std::vector<HartreeFock::ShellPair> &shell_pairs);

    // The SCF's α: static, or at the laser frequency when `laser_wavelength`
    // is set (the SCF's own (A − B) from OrbitalHessian::minus).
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
