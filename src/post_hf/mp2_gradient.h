#ifndef HF_POSTHF_MP2_GRADIENT_H
#define HF_POSTHF_MP2_GRADIENT_H

#include <Eigen/Core>
#include <expected>
#include <functional>
#include <string>
#include <vector>

#include "base/types.h"
#include "integrals/shellpair.h"
#include "post_hf/mp2.h"

namespace HartreeFock::Correlation
{
    struct RMP2GradientIntermediates
    {
        Eigen::MatrixXd electronic_gradient;
        Eigen::MatrixXd P_mo;
        Eigen::MatrixXd P_ao;
        Eigen::MatrixXd W_ao;
        Eigen::MatrixXd P_total_ao;
        Eigen::MatrixXd P_gamma_ao;
        Eigen::MatrixXd im1_ao;
        Eigen::MatrixXd zeta_ao;
        Eigen::MatrixXd vhf_s1occ_ao;
        Eigen::MatrixXd overlap_gradient;
    };

    // Orbital-basis half of the RMP2 gradient: the unrelaxed correlation
    // density, its Coulomb/exchange response, the orbital Lagrangian, and the
    // Z-vector right-hand side Xvo. None of this touches derivative integrals,
    // so it is shared between build_rmp2_gradient_intermediates (which then
    // does solve_rhf_cphf + the derivative sweeps) and the double-hybrid
    // gradient path (which solves Xvo against the KS orbital Hessian instead).
    // It runs over the full SCF orbital space (mo_coeff, mo_energy); with
    // mp2_frozen, T2 and doo/dvv cover only the active orbitals inside it, and
    // dm1_corr_mo carries the frozen-active blocks too.
    struct RMP2Lagrangian
    {
        int n_occ = 0;                // full space
        int n_virt = 0;               // full space
        Eigen::MatrixXd mo_coeff;     // the full SCF orbitals, working basis
        Eigen::VectorXd mo_energy;

        Eigen::MatrixXd doo;          // gamma^1 occ-occ block (depletion sign)
        Eigen::MatrixXd dvv;          // gamma^1 virt-virt block
        Eigen::MatrixXd dm1_corr_mo;  // symmetrized doo/dvv on the diagonal blocks
        Eigen::MatrixXd dm1_corr_ao;  // C dm1_corr_mo C^T
        Eigen::MatrixXd veff_corr_ao; // 2*(J - 1/2 K)[dm1_corr_ao]
        Eigen::MatrixXd imat_ao;      // orbital Lagrangian, AFTER the -1 flip
        Eigen::MatrixXd imat_mo;      // C^T imat_ao S C
        Eigen::MatrixXd Xvo;          // Z-vector RHS, n_virt x n_occ

        std::vector<double> dm2buf_full; // T2->AO 2-RDM buffer, dense path only (empty under RI)
    };

    // Mean-field response applied to an AO density, i.e. the quantity
    // build_veff_from_density returns for HF ( J[d] - 1/2 K[d] ). The
    // double-hybrid gradient path passes a closure computing the KS response
    // J[d] - 1/2 c_x K[d] + V_xc_response[d] instead. Null => HF (RMP2 path,
    // byte-identical). See docs/DOUBLE_HYBRID_GRADIENT_KS_VEFF_SCOPE.md.
    using KsVeffFn = std::function<Eigen::MatrixXd(const Eigen::MatrixXd &density)>;

    std::expected<RMP2Lagrangian, std::string> build_rmp2_lagrangian(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const RMP2Result &result,
        const KsVeffFn &ks_veff = {});

    // Relaxed one-particle density and energy-weighted density, given the
    // Lagrangian and the solved Z-vector z (n_virt x n_occ). The Z-vector
    // operator is the caller's choice -- solve_rhf_cphf for RMP2, the KS
    // orbital Hessian for a double hybrid -- but everything downstream of it
    // (relaxed P, zeta, the symmetrized imat, vhf_s1occ, W) is identical, so
    // it lives here and both paths call it.
    struct RMP2RelaxedDensity
    {
        Eigen::MatrixXd P_mo;                 // 2*I + gamma^1_diag + z_ov
        Eigen::MatrixXd P_ao;                 // C P_mo C^T
        Eigen::MatrixXd dm1_corr_relaxed_ao;  // P_ao - 2*C_occ C_occ^T
        Eigen::MatrixXd zeta_ao;              // W_ref + C (zeta_w .* corr_relaxed_mo) C^T
        Eigen::MatrixXd imat_ao;              // symmetrized orbital Lagrangian, AO
        Eigen::MatrixXd vhf_s1occ_ao;         // occ-projected veff of the relaxed correction
        Eigen::MatrixXd W_ao;                 // 0.5*(zeta + zeta^T - imat - imat^T) + vhf_s1occ
    };

    // `ks_veff` (optional): same KS mean-field response as build_rmp2_lagrangian,
    // used for vhf_s1occ_ao. Null => HF (RMP2 path, byte-identical).
    std::expected<RMP2RelaxedDensity, std::string> build_rmp2_energy_weighted_density(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const RMP2Result &result,
        const RMP2Lagrangian &lagrangian,
        const Eigen::MatrixXd &z,
        const KsVeffFn &ks_veff = {});

    struct UMP2GradientIntermediates
    {
        Eigen::MatrixXd electronic_gradient;
        Eigen::MatrixXd P_alpha_ao;
        Eigen::MatrixXd P_beta_ao;
        Eigen::MatrixXd P_alpha_corr_ao;
        Eigen::MatrixXd P_beta_corr_ao;
        Eigen::MatrixXd P_total_ao;
        Eigen::MatrixXd W_ao;
        // build_romp2_gradient_intermediates only: max |Y − Yᵀ| of the full
        // orbital Lagrangian, which the Z-vector (nonredundant rotations) and
        // the functional's invariance (redundant ones) make zero.
        double lagrangian_asymmetry = 0.0;
    };

    // Optionally hand build_rmp2_gradient_intermediates a Lagrangian + Z-vector
    // solved elsewhere. The double-hybrid gradient path uses this to inject a
    // c_PT2-scaled Lagrangian and a Z-vector solved against the KS orbital
    // Hessian (not solve_rhf_cphf). Both pointers must be set or both null.
    struct RMP2PreSolved
    {
        const RMP2Lagrangian *lagrangian = nullptr;
        const Eigen::MatrixXd *z = nullptr; // n_virt x n_occ
        // KS mean-field response for vhf_s1occ in the internal
        // build_rmp2_energy_weighted_density call (N3.5.5). The injected
        // `lagrangian` already carries the KS veff in its veff_corr_ao/Xvo;
        // this covers the one veff site downstream of the Z-vector. Null => HF.
        KsVeffFn ks_veff = {};
    };

    // Public gradient-builder surface now consumes an explicit MP2 kernel
    // result instead of re-running MP2 internally.
    std::expected<RMP2GradientIntermediates, std::string> build_rmp2_gradient_intermediates(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const RMP2Result &result,
        RMP2PreSolved presolved = {});

    std::expected<UMP2GradientIntermediates, std::string> build_ump2_gradient_intermediates(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const UMP2Result &result);

    // ROMP2 gradient intermediates (docs/ROHF_CORRELATION_SCOPE.md step 2b),
    // from romp2_kernel's semicanonical result. Every one-particle term
    // (doubles γ¹, singles t_ia = f_ia / (ε_i − ε_a), the Z-vector, HF) is
    // Σ_σ tr(F_σ Γ_σ); per spin, with γ_σ, f_σ = Cᵀ F_σ C and n_σ in that
    // spin's MO basis, its orbital Lagrangian is Y_σ = 2(γ_σ f_σ + n_σ g_σ),
    // g_σ = Cᵀ G_σ[Γ] C, plus 2 Cᵀ S Imat_σᵀ C from the pair density.
    // The antisymmetric part of Σ_σ Y_σ in the common ROHF basis is the
    // right-hand side of solve_rohf_cphf; the symmetric part is the overlap
    // term. A UHF reference takes solve_uhf_cphf instead and no singles: the
    // UMP2 gradient by a second route, which checks this one. With
    // mp2_frozen, the response runs over each spin's full orbitals, with
    // per-spin frozen–active blocks D_fp = (Y − Yᵀ)_fp / (2(ε_f − ε_p))
    // (docs/ROMP2_FROZEN_CORE_GRADIENT.md).
    std::expected<UMP2GradientIntermediates, std::string> build_romp2_gradient_intermediates(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const UMP2Result &result);
} // namespace HartreeFock::Correlation

// MP2 gradient workflows: the MP2 kernel, its gradient intermediates and the
// nuclear repulsion term. They sit with MP2, above the gradient primitives.
namespace HartreeFock::Gradient
{
        // Analytic RMP2 nuclear gradient from the relaxed MP2 density and
        // Z-vector response.
        // Returns natoms×3 matrix in Ha/Bohr.
        // Requires a converged RHF reference and correlation = RMP2.
        std::expected<Eigen::MatrixXd, std::string> compute_rmp2_gradient(
            HartreeFock::Calculator &calc,
            const std::vector<HartreeFock::ShellPair> &shell_pairs);

        // Analytic UMP2 nuclear gradient from spin-resolved UMP2 density and
        // pair-density intermediates.
        // Returns natoms×3 matrix in Ha/Bohr.
        // Requires a converged UHF reference and correlation = UMP2.
        std::expected<Eigen::MatrixXd, std::string> compute_ump2_gradient(
            HartreeFock::Calculator &calc,
            const std::vector<HartreeFock::ShellPair> &shell_pairs);

        // Analytic ROMP2 (semicanonical ROHF-MP2) nuclear gradient
        // (build_romp2_gradient_intermediates). Requires a converged ROHF
        // reference and either MP2 keyword; mp2_frozen is honoured.
        std::expected<Eigen::MatrixXd, std::string> compute_romp2_gradient(
            HartreeFock::Calculator &calc,
            const std::vector<HartreeFock::ShellPair> &shell_pairs);

} // namespace HartreeFock::Gradient

#endif
