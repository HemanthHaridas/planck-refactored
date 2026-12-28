#ifndef HF_FREQ_ANALYTIC_HESSIAN_H
#define HF_FREQ_ANALYTIC_HESSIAN_H

// Analytic RHF Hessian (docs/ANALYTIC_HESSIAN.md, part B).

#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/types.h"

namespace HartreeFock::Freq
{
    // The orbital response to every nuclear coordinate x = 3·atom + dir
    // (step 8), with the first-derivative matrices it is built from.
    // What a closed-shell KS reference adds to the RHF Hessian (docs/
    // ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step 2.2), supplied by the DFT layer so
    // this library needs no grid: the explicit XC Hessian and the XC
    // derivative Fock V_xc^x (working basis) at fixed density, the exact
    // exchange fraction c, and f_xc, which maps symmetric AO density
    // perturbations (working basis) to their δV_xc in one grid pass. Every
    // two-electron response build is then J − ½cK + f_xc. A range-separated
    // hybrid adds − ½ c_sr K_SR(ω) (erfc kernel) wherever K enters: the
    // response, the derivative Fock and the explicit ERI Hessian.
    struct KSHessianTerms
    {
        double exact_exchange = 1.0;
        double short_range_exchange = 0.0, omega = 0.0;
        Eigen::MatrixXd xc_hessian;
        std::vector<Eigen::MatrixXd> xc_fock;
        std::function<std::expected<std::vector<Eigen::MatrixXd>, std::string>(const std::vector<Eigen::MatrixXd> &)> fxc;
    };

    struct NuclearResponse
    {
        // Working AO basis (spherical or Cartesian), one per coordinate.
        std::vector<Eigen::MatrixXd> S1; // S^x
        std::vector<Eigen::MatrixXd> F1; // F^x = h^x + G^x[P], the Fock derivative at fixed density
        // The coordinates solved for (all 3N, or those of the symmetry-unique
        // atoms), and U^x for each: the vo block (n_virt × n_occ) from the
        // CPHF; the oo block is −½ S^x_oo by orthonormality and is not stored.
        std::vector<std::size_t> columns;
        std::vector<Eigen::MatrixXd> U;
        // UHF (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step 1.3): F1 and U are then α, and
        // these β; empty for RHF.
        std::vector<Eigen::MatrixXd> F1b, Ub;
        int batched_actions = 0; // operator applications, all coordinates together
    };

    // Why the analytic Hessian cannot run this calculation, or nothing when it
    // can: the one list of refusals behind `hessian analytic` (which reports
    // it) and `hessian auto` (which falls back to finite differences).
    std::optional<std::string> analytic_hessian_refusal(const HartreeFock::Calculator &calculator);
    // Its first rules, which the input alone decides: the driver asks them
    // before the SCF.
    std::optional<std::string> analytic_hessian_input_refusal(const HartreeFock::Calculator &calculator);

    // The 3N coupled-perturbed HF equations on the SCF's own orbital Hessian,
    // all right-hand sides in one block solve (one integral pass per
    // iteration):
    //   (e_a − e_i) U_ai + [G(dP_U)]_ai
    //       = −(F^x_ai − e_i S^x_ai) + 2 [C_vᵀ G(C_o S^x_oo C_oᵀ) C_o]_ai,
    // G = J − ½K, dP_U = 2 (C_v U C_oᵀ + transpose). The last term is the
    // response of the fixed oo block U_oo = −½ S^x_oo. Convention as PySCF's
    // hessian.rhf.solve_mo1 (cphf.solve with s1).
    // For a UHF reference it solves both spins in one block, as PySCF's
    // hessian.uhf.solve_mo1 (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step 1.3).
    //
    // `columns` limits the solve to those coordinates (empty: all 3N); S^x
    // and F^x are built for every coordinate.
    //
    // Converged closed-shell RHF, Cartesian or spherical basis, ECPs included;
    // RI-JK and PCM refused by name (scope step 11).
    std::expected<NuclearResponse, std::string> solve_nuclear_response(
        const HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::vector<std::size_t> columns = {},
        const KSHessianTerms *ks = nullptr);

    // The nuclear repulsion Hessian, 3N × 3N, Ha/Bohr², on _standard.
    Eigen::MatrixXd nuclear_repulsion_hessian(const HartreeFock::Molecule &mol);

    // The analytic RHF Hessian (step 9), 3N × 3N Cartesian, Ha/Bohr²:
    // explicit 1e and ERI terms (steps 5, 6), nuclear repulsion, and the
    // orbital response (step 8), assembled as PySCF's hessian.rhf.hess_elec:
    //   4 Σ F^x ∘ (C U^y C_oᵀ) − 4 Σ S^x ∘ (C U^y ε_o C_oᵀ) − 2 Σ S^x_oo ∘ e1^y,
    // with U^y the full occupied-column response (oo block −½ S^y_oo) and
    // e1^y_ij = F^y_ij + [C_oᵀ G(dP^y) C_o]_ij − ½ S^y_ij (ε_i + ε_j).
    // The response is solved only for the columns of symmetry-unique atoms;
    // the images' columns come from H = D_R H D_Rᵀ (step 10).
    // UHF repeats it per spin; ROHF has its own assembly with no orbital
    // energies (docs/ROHF_ANALYTIC_HESSIAN.md).
    struct AnalyticHessianExtras
    {
        bool raman = false; // in: also the polarizability derivatives

        double asymmetry = 0.0; // max |H − Hᵀ| before symmetrizing
        // ∂p/∂x, rows in the HessianResult property layout: μ (3), then with
        // `raman` the static α (6); columns 3N atom-major, a.u. per Bohr.
        Eigen::MatrixXd property_derivatives;
        // ∂μ/∂x two ways: from the nuclear responses U^x and from the field
        // responses U^k (interchange); their max difference, a check. −1 when
        // only the nuclear route is computed (ROHF).
        double dipole_interchange = 0.0;
        double alpha_asymmetry = 0.0; // max |∂α_ab/∂x − ∂α_ba/∂x|, a check
    };
    // ks non-null: the closed-shell KS Hessian (RKS), without IR yet (step 2.4).
    std::expected<Eigen::MatrixXd, std::string> analytic_rhf_hessian(
        const HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        AnalyticHessianExtras *extras = nullptr,
        const KSHessianTerms *ks = nullptr);
}

#include "freq/hessian.h"

namespace HartreeFock::Freq
{
    // A frequency run's Hessian with `hessian analytic`: analytic_rhf_hessian
    // at the converged geometry, then vibrational_analysis, as compute_hessian
    // does after its displacements, with IR intensities from the analytic
    // dipole derivatives and, with `raman`, Raman activities from the analytic
    // static polarizability derivatives (Wigner 2n+1: first-order responses
    // only; docs/ANALYTIC_PROPERTY_DERIVATIVES.md). Correlated methods
    // and a laser wavelength (dynamic α) are refused.
    std::expected<HessianResult, std::string> compute_analytic_hessian(HartreeFock::Calculator &calculator);

    // The `hessian` keyword's choice, logged under `label`: analytic for
    // `analytic`, and for `auto` unless analytic_hessian_refusal names a
    // reason; otherwise compute_hessian. Every frequency-type run calls this.
    std::expected<HessianResult, std::string> compute_selected_hessian(HartreeFock::Calculator &calculator,
                                                                      const std::string &label);
}

#endif // HF_FREQ_ANALYTIC_HESSIAN_H
