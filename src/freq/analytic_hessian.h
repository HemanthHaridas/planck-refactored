#ifndef HF_FREQ_ANALYTIC_HESSIAN_H
#define HF_FREQ_ANALYTIC_HESSIAN_H

// Analytic RHF Hessian (docs/ANALYTIC_HESSIAN.md, part B).

#include <expected>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/types.h"

namespace HartreeFock::Freq
{
    // The orbital response to every nuclear coordinate x = 3·atom + dir
    // (step 8), with the first-derivative matrices it is built from.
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
        int batched_actions = 0; // operator applications, all coordinates together
    };

    // The 3N coupled-perturbed HF equations on the SCF's own orbital Hessian,
    // all right-hand sides in one block solve (one integral pass per
    // iteration):
    //   (e_a − e_i) U_ai + [G(dP_U)]_ai
    //       = −(F^x_ai − e_i S^x_ai) + 2 [C_vᵀ G(C_o S^x_oo C_oᵀ) C_o]_ai,
    // G = J − ½K, dP_U = 2 (C_v U C_oᵀ + transpose). The last term is the
    // response of the fixed oo block U_oo = −½ S^x_oo. Convention as PySCF's
    // hessian.rhf.solve_mo1 (cphf.solve with s1).
    //
    // `columns` limits the solve to those coordinates (empty: all 3N); S^x
    // and F^x are built for every coordinate.
    //
    // Converged closed-shell RHF, Cartesian or spherical basis, ECPs included;
    // RI-JK and PCM refused by name (scope step 11).
    std::expected<NuclearResponse, std::string> solve_nuclear_response(
        const HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::vector<std::size_t> columns = {});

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
    // `asymmetry` receives max |H − Hᵀ| before symmetrizing, a diagnostic.
    std::expected<Eigen::MatrixXd, std::string> analytic_rhf_hessian(
        const HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        double *asymmetry = nullptr);
}

#include "freq/hessian.h"

namespace HartreeFock::Freq
{
    // A frequency run's Hessian with `hessian analytic`: analytic_rhf_hessian
    // at the converged geometry, then vibrational_analysis, as compute_hessian
    // does after its displacements. No property derivatives (IR and Raman need
    // the semi-numerical loop); `raman` and correlated methods are refused.
    std::expected<HessianResult, std::string> compute_analytic_hessian(HartreeFock::Calculator &calculator);
}

#endif // HF_FREQ_ANALYTIC_HESSIAN_H
