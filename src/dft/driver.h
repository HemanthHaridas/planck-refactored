#ifndef DFT_DRIVER_H
#define DFT_DRIVER_H

#include <expected>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "ao_grid.h"
#include "base/grid.h"
#include "base/types.h"
#include "base/wrapper.h"
#include "dh_pt2_gradient.h"
#include "dh_zvector.h"
#include "udh_driver.h"
#include "integrals/shellpair.h"
#include "ks_matrix.h"
#include "response_packing.h"
#include "solvation/pcm.h"
#include "xc_grid.h"

namespace DFT::Driver
{

    struct Options
    {
        bool use_symmetry = true;
        bool use_sao_blocking = true;
        bool save_checkpoint = false;
        bool print_grid_summary = true;
        // Validation-only capture of the detailed UKS global-DH ledger.  A
        // null pointer is the normal production route; the qualified gradient
        // is still computed and reported without retaining this sidecar.
        UDHGradientResult *udh_gradient_validation = nullptr;
        // Validation-only coefficient sweep on the same parent functional;
        // ignored without the ledger pointer. No input/CLI keyword exposes it.
        std::optional<double> udh_pt2_scale_validation;
    };

    struct PreparedSystem
    {
        std::vector<HartreeFock::ShellPair> shell_pairs;
        MolecularGrid molecular_grid;
        // AO values/gradients, screened per point block. The SCF density, XC
        // matrix and XC gradient run on it directly.
        ScreenedAOGrid ao_blocks;
        // Dense arrays for the consumers not yet ported to blocks (Hessian-
        // vector products, double hybrids, TDDFT), built from ao_blocks on
        // first use. Set ao_blocks only through set_ao_blocks.
        mutable std::optional<AOGridEvaluation> ao_dense;
        [[nodiscard]] const AOGridEvaluation &dense_ao() const
        {
            if (!ao_dense)
                ao_dense = to_dense(ao_blocks);
            return *ao_dense;
        }
        void set_ao_blocks(ScreenedAOGrid blocks)
        {
            ao_blocks = std::move(blocks);
            ao_dense.reset();
        }
        GridPreset grid_preset;
        // The immutable quadrature policy used to build molecular_grid.  Keep
        // it beside the geometry-dependent grid so derivative/rebuild paths
        // cannot accidentally re-resolve a different rule.
        ResolvedGridSpec grid_spec;
        std::optional<HartreeFock::Solvation::PCMState> pcm;
        // VV10 nonlocal correlation (docs/META_GGA_SCOPE.md step 4): its own
        // grid, PySCF's nlcgrids default (level 3, NWChem pruning =
        // pyscf-nwchem-2.13@normal), and the functional's (b, C). Absent
        // unless the exchange functional carries VV10.
        struct VV10Grid
        {
            MolecularGrid grid;
            ScreenedAOGrid ao;
            double b = 0.0, C = 0.0;
        };
        std::optional<VV10Grid> vv10;
    };

    struct Result
    {
        double total_energy = 0.0;
        double xc_energy = 0.0;
        double integrated_electrons = 0.0;
        double solvation_energy = 0.0;
        double dispersion_energy = 0.0; // D3 or D4, already in total_energy
        double pt2_energy = 0.0;        // scaled double-hybrid PT2, already in total_energy
        bool converged = false;
    };

    // Restricted-KS Eq. (41)/(27) portion of the double-hybrid driver. The
    // returned direct J/K callbacks borrow `prepared`'s shell pairs, so that
    // storage must outlive the result; XC owns an immutable snapshot. This helper does not assemble derivative
    // integrals or a final nuclear gradient.
    struct DHEq41ZVectorProducts : Gradient::DHStationaryProducts
    {
        Gradient::DHEq41ResponseOperator response_operator;
        Eigen::MatrixXd z_ai;
        double residual_max_abs = 0.0;
        Gradient::DHZVectorStatistics solver;
    };

    [[nodiscard]] std::expected<DHEq41ZVectorProducts, std::string>
    build_dh_eq41_response_and_solve_zvector(
        HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        double exact_exchange_coefficient,
        const HartreeFock::Correlation::RMP2Result &pt2_result,
        double c_pt2,
        const Gradient::DHZVectorOptions &solver_options = {});

    // Correction-only Eq. (33) derivative producer. The normal production
    // result supplies direct h/S and ERI contractions rather than retaining
    // all-coordinate AO derivative arrays; dense arrays remain available to
    // the typed reference/test adapter. Coordinates are atom-major:
    // index = 3 * atom + Cartesian component.
    [[nodiscard]] std::expected<Gradient::DHEq33NonXCDerivatives, std::string>
    build_dh_eq33_derivative_integrals(const HartreeFock::Calculator &calculator);

    // The five Eq. 40 MO-ERI sectors from the conventional AO tensor, with
    // electron 1 in (c_occ, c_virt) and electron 2 in (c_occ_2, c_virt_2).
    // RKS passes one frame twice; UKS passes each spin pair. Empty frames
    // give empty sectors.
    [[nodiscard]] std::expected<Gradient::DHMolecularERIBlocks, std::string>
    build_dh_eq40_mo_eri_blocks_direct(const std::vector<double> &eri_ao, std::size_t nao,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ_2,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt_2);

    // TDDFT excitation-space and finite-difference XC kernel machinery
    // (docs/DFT_ANALYTIC_FXC_HESSIAN.md, F3.1). These were originally
    // internal-linkage helpers inside driver.cpp's anonymous namespace; moved
    // here (definitions relocated in driver.cpp, unchanged otherwise) so F3's
    // own verification can call the existing FD-kernel oracle
    // (build_unrestricted_xc_kernel_blocks / build_closed_shell_xc_kernel_blocks)
    // directly from a standalone test binary, instead of only from inside the
    // TDDFT code path. ResponseExcitationSpace represents an arbitrary
    // occ-virt subset -- nothing here is TDDFT-specific, which is exactly why
    // F1's own scoping reused it as the SOSCF orbital-Hessian excitation
    // space rather than inventing a new type.
    struct ResponseExcitationSpace
    {
        std::string spin_label;
        int n_occ = 0;
        int n_virt = 0;
        int mo_offset = 0;
        Eigen::MatrixXd C_occ;
        Eigen::MatrixXd C_virt;
        Eigen::VectorXd occ_energies;
        Eigen::VectorXd virt_energies;
        std::vector<std::string> mo_symmetry;

        [[nodiscard]] int nov() const noexcept
        {
            return n_occ * n_virt;
        }

        [[nodiscard]] int flat_index(int i, int a) const noexcept
        {
            return i * n_virt + a;
        }
    };

    struct ResponseEigenpair
    {
        double omega = 0.0;
        Eigen::VectorXd x;
        Eigen::VectorXd y;
    };

    Eigen::MatrixXd transition_density_matrix(
        const Eigen::Ref<const Eigen::VectorXd> &occupied,
        const Eigen::Ref<const Eigen::VectorXd> &virtual_orbital);

    // TDDFT XC kernel blocks: the analytic f_xc (prepare_uks_xc_kernel) applied
    // to each (occ,virt) transition density in `spaces`, projected onto every
    // target space. Expects polarized functionals and Cartesian AO quantities.
    // It used to be a central difference of V_xc, which broke on the
    // discontinuous wPBEh (HSE) potential (docs/WPBEH_S_SCALING_SCOPE.md).
    std::expected<std::vector<std::vector<Eigen::MatrixXd>>, std::string> build_unrestricted_xc_kernel_blocks(
        const PreparedSystem &prepared,
        const std::vector<ResponseExcitationSpace> &spaces,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_beta_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional);

    std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string> build_closed_shell_xc_kernel_blocks(
        const PreparedSystem &prepared,
        const ResponseExcitationSpace &space,
        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional);

    // slice_begin/slice_end restrict the density/XC evaluation to this rank's
    // grid-point slice (MPI). slice_end < 0 (default) = whole grid; the
    // gradient/TDDFT callers pass no slice and stay byte-identical. The returned
    // xc_grid's total_energy / integrated_electrons are then PARTIAL (slice
    // only) and must be scalar-reduced by the SCF caller before use.
    std::expected<XCGridEvaluation, std::string>
    evaluate_current_density_and_xc(
        const HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        Eigen::Index slice_begin = 0,
        Eigen::Index slice_end = -1);

    // xc_point_begin/xc_point_end restrict XC assembly to this rank's slice and
    // reduce the nb^2 XC matrix internally (J/K reduce themselves). xc_point_end
    // < 0 (default) = whole grid, no reduce.
    std::expected<KSPotentialMatrices, std::string>
    assemble_current_ks_potential(
        HartreeFock::Calculator &calculator,
        PreparedSystem &prepared,
        const XCGridEvaluation &xc_grid,
        Eigen::Index xc_point_begin = 0,
        Eigen::Index xc_point_end = -1);

    std::expected<PreparedSystem, std::string>
    prepare(HartreeFock::Calculator &calculator, const Options &options = {});

    // Compute core: runs the KS-DFT workflow and returns the Result. Consumed by
    // the CLI entry below and directly by any caller that wants the structured
    // result rather than the process exit code.
    std::expected<Result, std::string>
    run(HartreeFock::Calculator &calculator, const Options &options = {});

    // CLI entry, the exact peer of HartreeFock::Driver::run: the DFT banner, the
    // compute core above, the energy / convergence / multipole report, timing,
    // and optional JSON dump. Returns the process exit code. Both planck-dft and
    // the unified planck-mpi reduce to a thin parse-then-dispatch shell that
    // calls this. `calculator` must already be parsed with its checkpoint path
    // set.
    std::expected<int, std::string> run(
        HartreeFock::Calculator &calculator,
        const std::string &input_file,
        const std::string &json_path);

} // namespace DFT::Driver

#endif // DFT_DRIVER_H
