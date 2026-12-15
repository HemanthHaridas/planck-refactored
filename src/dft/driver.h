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
#include "dh_integrals.h"
#include "dh_pt2_gradient.h"
#include "dh_zvector.h"
#include "udh_driver.h"
#include "integrals/shellpair.h"
#include "ks_matrix.h"
#include "ks_potential.h"
#include "prepared_system.h"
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



    // The excitation space and eigenpair of the TDDFT and SOSCF response
    // (docs/DFT_ANALYTIC_FXC_HESSIAN.md, F3.1). The XC kernel-block builders
    // that consume them are file-local in driver.cpp again (A3 S0): no test
    // calls them. ResponseExcitationSpace represents an arbitrary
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
