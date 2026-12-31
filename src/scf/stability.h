#ifndef HF_SCF_STABILITY_H
#define HF_SCF_STABILITY_H

#include <Eigen/Core>
#include <expected>
#include <functional>
#include <string>
#include <vector>

#include "base/types.h"
#include "integrals/shellpair.h"

namespace HartreeFock::SCF
{
    // Result of one channel of the stability analysis.
    //
    // A negative `lowest_eigenvalue` (below `-tol`) means an instability has
    // been detected: an orbital rotation along `lowest_mode` lowers the energy.
    // `lowest_mode` is shaped [n_virt × n_occ] and is the eigenvector reshaped
    // back into the natural virtual-by-occupied layout.
    struct StabilityChannel
    {
        std::string label;              // human-readable channel name
        bool is_unstable = false;       // lowest_eigenvalue < -tol
        double lowest_eigenvalue = 0.0; // signed lowest eigenvalue
        Eigen::MatrixXd lowest_mode;    // reshaped [n_virt x n_occ]
        // For UHF spin-flip: separate alpha→beta and beta→alpha blocks of the
        // mode are stored here; otherwise empty.
        Eigen::MatrixXd lowest_mode_beta;
        // ROHF: the mode as the full antisymmetric MO rotation generator
        // [nmo × nmo] over the three nonredundant blocks; lowest_mode is empty.
        Eigen::MatrixXd generator;
    };

    struct StabilityReport
    {
        // RHF channels (populated when reference is RHF):
        //   internal_real    — RHF → another real RHF (lowest eig of A^S + B^S)
        //   internal_complex — RHF → complex orbital RHF (lowest eig of A^S - B^S)
        //   external_triplet — RHF → UHF (lowest eig of A^T - B^T)
        //
        // UHF channels (populated when reference is UHF):
        //   internal_uhf     — UHF → another real UHF (spin-conserving A + B)
        //   external_ghf     — UHF → GHF (spin-flip / non-collinear)
        std::vector<StabilityChannel> channels;
        bool any_unstable = false;
    };

    // Analyze the stability of a converged RHF reference. Builds the closed-shell
    // singlet and triplet orbital Hessian blocks in the canonical-MO basis,
    // diagonalizes each, and returns the lowest eigenvalues + eigenvectors.
    //
    // Tolerance `tol` (default 1e-5 Hartree): an eigenvalue is reported as an
    // instability when it falls below `-tol`. Values in `(-tol, 0)` are treated
    // as numerical zeros and reported as stable.
    //
    // Cost: O((n_virt * n_occ)^2) memory for the dense Hessian per channel.
    std::expected<StabilityReport, std::string> analyze_rhf_stability(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        double tol = 1e-5);

    // Analyze the stability of a converged UHF reference. Builds the
    // spin-resolved orbital Hessian in the αα/ββ/αβ/βα blocks and reports the
    // lowest eigenvalues for the spin-conserving (internal) and spin-flip
    // (external → GHF) sectors.
    std::expected<StabilityReport, std::string> analyze_uhf_stability(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        double tol = 1e-5);

    // Analyze the stability of a converged ROHF reference: the lowest eigenvalue
    // of the ROHF orbital Hessian (Correlation::OrbitalHessian::rohf) over the
    // closed→open, closed→virtual and open→virtual rotations of the common
    // orbitals. Reported as ½ the eigenvalue of that operator (½ ∂²E/∂x∂x), so
    // a closed-shell ROHF gives the RHF real-internal value, and it equals
    // PySCF's rohf_internal / 4, the RHF factor (docs/KS_STABILITY.md). ROHF →
    // UHF is not a stability test: ROHF is not a stationary point of UHF.
    std::expected<StabilityReport, std::string> analyze_rohf_stability(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        double tol = 1e-5);

    // The rotation half of an internal follow: U = exp(step * mode) applied to
    // the occupied/virtual MOs of each spin, densities rebuilt, SCF state reset
    // so the next SCF starts from them. The caller re-runs the SCF.
    std::expected<void, std::string> rotate_along_internal_mode(
        HartreeFock::Calculator &calculator,
        const StabilityChannel &channel,
        double step_scale = 0.05);

    // RHF → UHF triplet mode: switch the calculator to UHF, β HOMO–LUMO mix
    // plus ±step·mode, densities seeded for a re-run (HF and RKS → UKS).
    std::expected<void, std::string> promote_rhf_to_uhf_along_triplet_mode(
        HartreeFock::Calculator &calculator,
        const StabilityChannel &channel,
        double step_scale = 0.05);

    // Which way a follow went: the re-converged total energy, and whether it is the
    // mode's negative that was followed.
    struct FollowOutcome
    {
        double energy = 0.0;
        bool mirrored = false;
    };

    // Runs `attempt` from the same start along the mode and along its negative, and
    // leaves the calculator in the lower solution. An eigenvector's sign is
    // arbitrary, so it differs between machines, and the two directions can end in
    // different minima (NO2 / STO-3G ROHF: the unpaired electron on one oxygen or
    // the other). `attempt` seeds the orbitals from the channel it is given,
    // re-runs the SCF and returns the total energy. A direction whose SCF fails is
    // dropped; both failing is an error. Energies within 1e-8 Eh count as equal,
    // and the first is kept.
    std::expected<FollowOutcome, std::string> follow_both_directions(
        HartreeFock::Calculator &calculator,
        const StabilityChannel &channel,
        const std::function<std::expected<double, std::string>(const StabilityChannel &)> &attempt);

    // Apply the unstable rotation in `mode` to the current MO coefficients,
    // rebuild the density, clear DIIS, and re-run SCF, in both directions
    // (follow_both_directions). Returns the lower converged total energy. The
    // SCF type may change: when following an RHF → UHF (triplet) instability,
    // the calculator is switched to UHF before re-running.
    //
    // `mode` is the eigenvector returned from analyze_*_stability, reshaped
    // [n_virt x n_occ]. The rotation is `step * mode` with step = step_scale
    // (default 0.05 rad), raised to π/4 for deep instabilities (λ < −1e-2),
    // where 0.05 rad does not leave the saddle's basin.
    std::expected<double, std::string> follow_instability_and_rerun(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const StabilityChannel &channel,
        double step_scale = 0.05);

} // namespace HartreeFock::SCF

#endif // HF_SCF_STABILITY_H
