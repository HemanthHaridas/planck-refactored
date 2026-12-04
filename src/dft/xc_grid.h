#ifndef DFT_XC_GRID_H
#define DFT_XC_GRID_H

#include <expected>
#include <string>

#include <Eigen/Dense>

#include "ao_grid.h"
#include "base/grid.h"
#include "base/wrapper.h"

namespace DFT
{

    struct DensityChannelOnGrid
    {
        Eigen::VectorXd rho;
        Eigen::VectorXd grad_x;
        Eigen::VectorXd grad_y;
        Eigen::VectorXd grad_z;
        // Kinetic-energy density τ = ½ Σ_μν P_μν ∇φ_μ·∇φ_ν (libxc's
        // convention), filled only when a meta-GGA needs it; empty otherwise.
        Eigen::VectorXd tau;

        [[nodiscard]] Eigen::Index npoints() const noexcept
        {
            return rho.size();
        }

        [[nodiscard]] Eigen::VectorXd gradient_squared() const;

        [[nodiscard]] std::expected<double, std::string> integrated_density(const MolecularGrid &molecular_grid) const;
    };

    struct DensityOnGrid
    {
        bool polarized = false;
        DensityChannelOnGrid total;
        DensityChannelOnGrid alpha;
        DensityChannelOnGrid beta;

        [[nodiscard]] Eigen::Index npoints() const noexcept
        {
            return total.npoints();
        }

        [[nodiscard]] std::expected<double, std::string> integrated_electrons(const MolecularGrid &molecular_grid) const;
    };

    struct XCFunctionalGridResult
    {
        std::string name;
        int family = 0;
        bool polarized = false;
        bool uses_gradients = false;

        Eigen::VectorXd exc;            // per-particle XC energy density epsilon_xc(r)
        Eigen::MatrixXd vrho;           // npoints x (1 or 2)
        Eigen::MatrixXd vsigma;         // npoints x (0, 1, or 3)
        Eigen::MatrixXd vtau;           // npoints x (0, or 1 / 2 for a meta-GGA)
        Eigen::VectorXd energy_density; // rho_total(r) * epsilon_xc(r)

        double energy = 0.0;
    };

    struct XCGridEvaluation
    {
        DensityOnGrid density;

        XCFunctionalGridResult exchange;
        XCFunctionalGridResult correlation;

        Eigen::VectorXd exc;
        Eigen::MatrixXd vrho;
        Eigen::MatrixXd vsigma;
        Eigen::MatrixXd vtau; // npoints x 0 unless a meta-GGA is present
        Eigen::VectorXd energy_density;

        double exchange_energy = 0.0;
        double correlation_energy = 0.0;
        double total_energy = 0.0;
        // Shared metadata consumed later by both KS matrix assembly and the
        // analytic gradient path.
        double exact_exchange_coefficient = 0.0;
        double full_range_exchange_coefficient = 0.0;
        double short_range_exchange_coefficient = 0.0;
        double range_separation_omega = 0.0;
        double integrated_electrons = 0.0;
        // VV10 nonlocal correlation (docs/META_GGA_SCOPE.md step 4), on its own
        // grid: its energy (already in total_energy and correlation_energy)
        // and its Cartesian AO potential matrix, the same for both spins.
        // Empty when the functional has no VV10 part.
        double nlc_energy = 0.0;
        Eigen::MatrixXd nlc_matrix;
    };

    // VV10 (Vydrov and Van Voorhis 2010) on one grid, the formulation of
    // PySCF's dft.numint._vv10nlc: points with rho < 1e-8 are dropped on both
    // sides. Per point, exc is the energy per particle (beta + F/2), and vrho
    // and vsigma are the GGA-shaped derivatives of rho * exc for the total
    // density. Only outer points in [outer_begin, outer_end) are evaluated
    // (MPI slice; outer_end < 0 means all); the rest stay zero. energy is the
    // slice's sum of w rho exc.
    struct VV10Evaluation
    {
        Eigen::VectorXd exc, vrho, vsigma;
        double energy = 0.0;
    };
    std::expected<VV10Evaluation, std::string> evaluate_vv10(
        const MolecularGrid &grid,
        const DensityChannelOnGrid &total,
        double b, double C,
        Eigen::Index outer_begin = 0,
        Eigen::Index outer_end = -1);

    // with_tau also fills tau (meta-GGA; docs/META_GGA_SCOPE.md).
    // slice_begin/slice_end restrict the density/XC evaluation to a contiguous
    // grid-point slice for MPI rank partitioning. The output per-point arrays
    // stay full length (npoints) with points outside the slice left ZERO, so
    // downstream absolute-point indexing and the driver's MPI_SUM over disjoint
    // slices stay correct. slice_end < 0 (default) means all points => serial
    // and test call sites are byte-identical.
    std::expected<DensityOnGrid, std::string>
    evaluate_density_on_grid(
        const AOGridEvaluation &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
        Eigen::Index slice_begin = 0,
        Eigen::Index slice_end = -1,
        bool with_tau = false);

    std::expected<DensityOnGrid, std::string>
    evaluate_density_on_grid(
        const ScreenedAOGrid &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
        Eigen::Index slice_begin = 0,
        Eigen::Index slice_end = -1,
        bool with_tau = false);

    std::expected<DensityOnGrid, std::string>
    evaluate_density_on_grid(
        const AOGridEvaluation &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &beta_density,
        Eigen::Index slice_begin = 0,
        Eigen::Index slice_end = -1,
        bool with_tau = false);

    std::expected<DensityOnGrid, std::string>
    evaluate_density_on_grid(
        const ScreenedAOGrid &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &beta_density,
        Eigen::Index slice_begin = 0,
        Eigen::Index slice_end = -1,
        bool with_tau = false);

    // A meta-GGA needs density.*.tau (the AO-grid overloads below fill it
    // when either functional is a meta-GGA).
    std::expected<XCGridEvaluation, std::string>
    evaluate_xc_on_grid(
        const MolecularGrid &molecular_grid,
        const DensityOnGrid &density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional);

    std::expected<XCGridEvaluation, std::string>
    evaluate_xc_on_grid(
        const MolecularGrid &molecular_grid,
        const AOGridEvaluation &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        Eigen::Index slice_begin = 0,
        Eigen::Index slice_end = -1);

    std::expected<XCGridEvaluation, std::string>
    evaluate_xc_on_grid(
        const MolecularGrid &molecular_grid,
        const ScreenedAOGrid &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        Eigen::Index slice_begin = 0,
        Eigen::Index slice_end = -1);

    std::expected<XCGridEvaluation, std::string>
    evaluate_xc_on_grid(
        const MolecularGrid &molecular_grid,
        const AOGridEvaluation &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &beta_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        Eigen::Index slice_begin = 0,
        Eigen::Index slice_end = -1);

    std::expected<XCGridEvaluation, std::string>
    evaluate_xc_on_grid(
        const MolecularGrid &molecular_grid,
        const ScreenedAOGrid &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &beta_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        Eigen::Index slice_begin = 0,
        Eigen::Index slice_end = -1);

} // namespace DFT

#endif // DFT_XC_GRID_H
