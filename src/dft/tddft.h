#ifndef DFT_TDDFT_H
#define DFT_TDDFT_H

#include <expected>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/types.h"
#include "base/wrapper.h"
#include "prepared_system.h"

namespace DFT::Driver
{

    // The excitation space and eigenpair of the TDDFT and SOSCF response
    // (docs/DFT_ANALYTIC_FXC_HESSIAN.md, F3.1). The XC kernel-block builders
    // that consume them are file-local in tddft.cpp (A3 S0, S5): no test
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

        struct LinearResponseContribution
        {
            int occupied = 0;
            int virtual_orbital = 0;
            double weight = 0.0;
            std::string spin_label;
            std::string occupied_symmetry;
            std::string virtual_symmetry;
        };

        struct LinearResponseRoot
        {
            int root = 0;
            double excitation_energy = 0.0;
            double excitation_energy_ev = 0.0;
            double wavelength_nm = 0.0;
            Eigen::Vector3d transition_dipole = Eigen::Vector3d::Zero();
            double oscillator_strength = 0.0;
            std::vector<LinearResponseContribution> dominant_contributions;
        };

    // TDDFT / linear response (Casida or TDA) on a converged KS reference:
    // builds A and B, solves for the lowest roots and prints the root table
    // and UV-Vis spectrum (the printing moves to the report layer in A3 S7).
    std::expected<std::vector<LinearResponseRoot>, std::string> run_linear_response(
        HartreeFock::Calculator &calculator,
        const Options &options,
        const DFT::XC::Functional &exchange_functional,
        const DFT::XC::Functional &correlation_functional);

} // namespace DFT::Driver

#endif // DFT_TDDFT_H
