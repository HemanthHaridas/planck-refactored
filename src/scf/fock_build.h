#ifndef HF_SCF_FOCK_BUILD_H
#define HF_SCF_FOCK_BUILD_H

#include <Eigen/Core>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/types.h"
#include "integrals/fock_accumulate.h"
#include "integrals/shellpair.h"

// The SCF's two-electron operator for given densities, for response, gradient
// and Hessian code. Below both scf.cpp and orbital_hessian.cpp, which each call
// it; the SCF loops use their own incremental direct builders.
namespace HartreeFock
{
    namespace SCF
    {
        // The point-group operations the direct builders reduce over, or none.
        inline const std::vector<HartreeFock::SignedAOSymOp> *integral_ops(const HartreeFock::Calculator &calc)
        {
            return calc._use_integral_symmetry ? &calc._integral_symmetry_ops : nullptr;
        }

        // Coulomb two-electron Fock G[P] (J - ½K for RHF; {J - K_α, J - K_β}
        // for UHF) of a density in the WORKING basis, returned in the working
        // basis: the SCF's own two-electron operator, fitted when the SCF ran
        // RI-JK (scf_ri_jk), exact otherwise. The one place response and
        // gradient code chooses between them. The integral builders are Cartesian: P is lifted with
        // to_cartesian and G brought back with to_working, both the identity
        // in Cartesian mode. For response and gradient code; the SCF's own
        // direct build adds incremental-Fock state on top of the same steps.
        std::expected<Eigen::MatrixXd, std::string> two_electron_fock(
            const HartreeFock::Calculator &calculator,
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const Eigen::MatrixXd &density);
        std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string> two_electron_fock_uhf(
            const HartreeFock::Calculator &calculator,
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const Eigen::MatrixXd &density_alpha,
            const Eigen::MatrixXd &density_beta);
        // Several of these in one pass: one output per channel,
        // cj J[Pj] + ck K[Pk] in raw units (fock_accumulate.h, FockChannel),
        // densities and outputs in the working basis, each integral computed
        // once for every channel. two_electron_fock is the channel
        // {P, 1, P, −½}; two_electron_fock_uhf the pair {Pt, 1, Pσ, −1}; raw
        // exchange K_μν = Σ_λσ (μλ|νσ) D_λσ the channel {−, −, D, 1}. Pk may be
        // non-symmetric (the antisymmetric (A − B) trial densities of dynamic
        // response): the fused loop accumulates K(a,c) += D(b,d)·(ab|cd) per
        // distinct orbit tuple and assumes nothing about D's symmetry, and
        // build_ri_k takes its dense form for a non-symmetric D. RI-JK builds
        // each channel from the fitted J and K. `kernel` attenuates every
        // integral (exact integrals only; RI-JK refuses a non-Coulomb kernel).
        std::expected<std::vector<Eigen::MatrixXd>, std::string> fock_batch(
            const HartreeFock::Calculator &calculator,
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            std::span<const HartreeFock::Integrals::FockChannel> channels,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb, double omega = 0.0);
    } // namespace SCF
} // namespace HartreeFock

#endif // HF_SCF_FOCK_BUILD_H
